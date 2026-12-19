use crate::{TrainConfig, data::Dataset, now};
use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

#[derive(Clone)]
pub struct Store {
    pub root: PathBuf,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Project {
    pub id: String,
    pub name: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Run {
    pub id: String,
    pub project_id: String,
    pub dataset_id: String,
    pub state: String,
    pub config: TrainConfig,
    pub step: usize,
    pub total: usize,
    pub loss: Option<f64>,
    pub error: Option<String>,
    pub cancel: bool,
    pub created: i64,
}

impl Store {
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let s = Self {
            root: root.as_ref().to_path_buf(),
        };
        for d in ["datasets", "runs", "models"] {
            std::fs::create_dir_all(s.root.join(d))?;
        }
        s.conn()?.execute_batch("PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY,name TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS datasets(id TEXT PRIMARY KEY,project_id TEXT NOT NULL REFERENCES projects(id),ready INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,project_id TEXT NOT NULL REFERENCES projects(id),dataset_id TEXT NOT NULL REFERENCES datasets(id),state TEXT NOT NULL,config TEXT NOT NULL,step INTEGER NOT NULL DEFAULT 0,total INTEGER NOT NULL DEFAULT 0,loss REAL,error TEXT,cancel INTEGER NOT NULL DEFAULT 0,created INTEGER NOT NULL,heartbeat INTEGER NOT NULL DEFAULT 0);")?;
        Ok(s)
    }
    pub fn conn(&self) -> Result<Connection> {
        let c = Connection::open(self.root.join("trame.db"))?;
        c.busy_timeout(Duration::from_secs(5))?;
        c.execute_batch("PRAGMA foreign_keys=ON;")?;
        Ok(c)
    }
    pub fn id() -> String {
        uuid::Uuid::new_v4().to_string()
    }
    pub fn check_id(id: &str) -> Result<()> {
        uuid::Uuid::parse_str(id).context("Identifiant invalide")?;
        Ok(())
    }
    pub fn run_dir(&self, id: &str) -> Result<PathBuf> {
        Self::check_id(id)?;
        Ok(self.root.join("runs").join(id))
    }
    pub fn project(&self, id: &str) -> Result<Project> {
        self.conn()?
            .query_row("SELECT id,name FROM projects WHERE id=?1", [id], |r| {
                Ok(Project {
                    id: r.get(0)?,
                    name: r.get(1)?,
                })
            })
            .context("Projet introuvable")
    }
    pub fn projects(&self) -> Result<Vec<Project>> {
        Ok(self
            .conn()?
            .prepare("SELECT id,name FROM projects ORDER BY rowid DESC")?
            .query_map([], |r| {
                Ok(Project {
                    id: r.get(0)?,
                    name: r.get(1)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?)
    }
    pub fn create_project(&self, name: &str) -> Result<Project> {
        ensure!(
            !name.trim().is_empty() && name.len() <= 120,
            "Nom requis, 120 caractères maximum"
        );
        let p = Project {
            id: Self::id(),
            name: name.trim().into(),
        };
        self.conn()?
            .execute("INSERT INTO projects VALUES(?1,?2)", params![p.id, p.name])?;
        Ok(p)
    }
    pub fn save_dataset(&self, project: &str, input: &str) -> Result<(String, Dataset)> {
        self.project(project)?;
        let d = crate::data::validate(input, 42);
        let id = Self::id();
        let dir = self.root.join("datasets").join(&id);
        std::fs::create_dir(&dir)?;
        std::fs::write(dir.join("source.jsonl"), input)?;
        std::fs::write(dir.join("dataset.json"), serde_json::to_vec_pretty(&d)?)?;
        for (name, rows) in [
            ("train", &d.train),
            ("validation", &d.validation),
            ("test", &d.test),
        ] {
            use std::io::Write;
            let mut f = std::fs::File::create(dir.join(format!("{name}.jsonl")))?;
            for row in rows {
                writeln!(f, "{}", serde_json::to_string(row)?)?;
            }
        }
        self.conn()?.execute(
            "INSERT INTO datasets VALUES(?1,?2,?3)",
            params![id, project, d.ready()],
        )?;
        Ok((id, d))
    }
    pub fn dataset(&self, id: &str) -> Result<Dataset> {
        Self::check_id(id)?;
        Ok(serde_json::from_slice(&std::fs::read(
            self.root.join("datasets").join(id).join("dataset.json"),
        )?)?)
    }
    pub fn datasets(&self, project: &str) -> Result<Vec<String>> {
        Ok(self
            .conn()?
            .prepare("SELECT id FROM datasets WHERE project_id=?1 ORDER BY rowid DESC")?
            .query_map([project], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    }
    pub fn enqueue(&self, project: &str, dataset: &str, cfg: &TrainConfig) -> Result<String> {
        cfg.validate()?;
        self.project(project)?;
        let ready: bool = self
            .conn()?
            .query_row(
                "SELECT ready FROM datasets WHERE id=?1 AND project_id=?2",
                params![dataset, project],
                |r| r.get(0),
            )
            .context("Jeu de données absent de ce projet")?;
        ensure!(
            ready && self.dataset(dataset)?.ready(),
            "Corriger les données avant l'entraînement"
        );
        let id = Self::id();
        std::fs::create_dir(self.run_dir(&id)?)?;
        self.conn()?.execute("INSERT INTO runs(id,project_id,dataset_id,state,config,created) VALUES(?1,?2,?3,'queued',?4,?5)",params![id,project,dataset,serde_json::to_string(cfg)?,now()])?;
        Ok(id)
    }
    fn row(r: &rusqlite::Row<'_>) -> rusqlite::Result<Run> {
        let raw: String = r.get(4)?;
        let config = serde_json::from_str(&raw).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(4, rusqlite::types::Type::Text, Box::new(e))
        })?;
        Ok(Run {
            id: r.get(0)?,
            project_id: r.get(1)?,
            dataset_id: r.get(2)?,
            state: r.get(3)?,
            config,
            step: r.get(5)?,
            total: r.get(6)?,
            loss: r.get(7)?,
            error: r.get(8)?,
            cancel: r.get(9)?,
            created: r.get(10)?,
        })
    }
    pub fn run(&self, id: &str) -> Result<Run> {
        Self::check_id(id)?;
        self.conn()?.query_row("SELECT id,project_id,dataset_id,state,config,step,total,loss,error,cancel,created FROM runs WHERE id=?1",[id],Self::row).context("Tâche introuvable")
    }
    pub fn runs(&self, project: &str) -> Result<Vec<Run>> {
        Ok(self.conn()?.prepare("SELECT id,project_id,dataset_id,state,config,step,total,loss,error,cancel,created FROM runs WHERE project_id=?1 ORDER BY created DESC,rowid DESC LIMIT 100")?.query_map([project],Self::row)?.collect::<rusqlite::Result<_>>()?)
    }
    pub fn claim(&self) -> Result<Option<String>> {
        let mut c = self.conn()?;
        let tx = c.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let busy: bool = tx.query_row(
            "SELECT EXISTS(SELECT 1 FROM runs WHERE state='running')",
            [],
            |r| r.get(0),
        )?;
        if busy {
            return Ok(None);
        }
        let id:Option<String>=tx.query_row("SELECT id FROM runs WHERE state='queued' AND cancel=0 ORDER BY created,rowid LIMIT 1",[],|r|r.get(0)).optional()?;
        if let Some(id) = &id {
            tx.execute(
                "UPDATE runs SET state='running',heartbeat=?2 WHERE id=?1",
                params![id, now()],
            )?;
        }
        tx.commit()?;
        Ok(id)
    }
    pub fn cancel(&self, id: &str) -> Result<()> {
        self.run(id)?;
        self.conn()?.execute("UPDATE runs SET cancel=1,state=CASE WHEN state='queued' THEN 'cancelled' ELSE state END WHERE id=?1 AND state IN ('queued','running')",[id])?;
        Ok(())
    }
    pub fn progress(&self, id: &str, step: usize, total: usize, loss: f64) -> Result<()> {
        ensure!(loss.is_finite(), "Loss non finie");
        self.conn()?.execute(
            "UPDATE runs SET step=?2,total=?3,loss=?4 WHERE id=?1 AND state='running'",
            params![id, step, total, loss],
        )?;
        Ok(())
    }
    pub fn heartbeat(&self, id: &str) -> Result<()> {
        self.conn()?.execute(
            "UPDATE runs SET heartbeat=?2 WHERE id=?1 AND state='running'",
            params![id, now()],
        )?;
        Ok(())
    }
    pub fn worker_alive(&self, id: &str) -> Result<bool> {
        Ok(self.conn()?.query_row(
            "SELECT state='running' AND cancel=0 AND heartbeat>?2 FROM runs WHERE id=?1",
            params![id, now() - 15],
            |r| r.get(0),
        )?)
    }
    pub fn finish(&self, id: &str, state: &str, error: Option<&str>) -> Result<()> {
        ensure!(
            ["succeeded", "failed", "cancelled", "interrupted"].contains(&state),
            "État terminal invalide"
        );
        self.conn()?.execute("UPDATE runs SET state=CASE WHEN cancel=1 THEN 'cancelled' ELSE ?2 END,error=?3 WHERE id=?1 AND state='running'",params![id,state,error])?;
        Ok(())
    }
    pub fn recover(&self) -> Result<()> {
        self.conn()?.execute("UPDATE runs SET state='interrupted',error='Worker interrompu ; créer une nouvelle tâche pour relancer.' WHERE state='running'",[])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uuid_paths_reject_traversal() {
        assert!(Store::check_id("../outside").is_err());
    }
    #[test]
    fn queue_transitions_are_persistent() -> Result<()> {
        let root = std::env::temp_dir().join(Store::id());
        let s = Store::new(&root)?;
        let p = s.create_project("Essai")?;
        let data=(0..5).map(|i|serde_json::json!({"messages":[{"role":"user","content":format!("q{i}")},{"role":"assistant","content":"yes"}]}).to_string()).collect::<Vec<_>>().join("\n");
        let (d, _) = s.save_dataset(&p.id, &data)?;
        let a = s.enqueue(&p.id, &d, &TrainConfig::default())?;
        let b = s.enqueue(&p.id, &d, &TrainConfig::default())?;
        assert_eq!(s.claim()?, Some(a.clone()));
        assert_eq!(s.claim()?, None);
        s.cancel(&b)?;
        assert_eq!(s.run(&b)?.state, "cancelled");
        s.cancel(&a)?;
        s.finish(&a, "succeeded", None)?;
        assert_eq!(s.run(&a)?.state, "cancelled");
        let c = s.enqueue(&p.id, &d, &TrainConfig::default())?;
        s.claim()?;
        s.finish(&c, "failed", Some("test"))?;
        assert_eq!(s.run(&c)?.state, "failed");
        let x = s.enqueue(&p.id, &d, &TrainConfig::default())?;
        s.claim()?;
        s.recover()?;
        assert_eq!(Store::new(&root)?.run(&x)?.state, "interrupted");
        drop(s);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
