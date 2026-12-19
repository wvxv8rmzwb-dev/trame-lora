use crate::hash;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Example {
    pub messages: Vec<Message>,
    #[serde(default)]
    pub group: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Issue {
    pub line: usize,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Dataset {
    pub sha256: String,
    pub train: Vec<Example>,
    pub validation: Vec<Example>,
    pub test: Vec<Example>,
    pub errors: Vec<Issue>,
    pub total: usize,
}

impl Dataset {
    pub fn ready(&self) -> bool {
        self.errors.is_empty()
            && !self.train.is_empty()
            && !self.validation.is_empty()
            && !self.test.is_empty()
    }
}

fn check(e: &Example) -> Result<()> {
    ensure!(
        e.messages.len() >= 2,
        "Deux messages minimum : user puis assistant"
    );
    ensure!(
        e.messages.last().is_some_and(|m| m.role == "assistant"),
        "La conversation doit finir par assistant"
    );
    let mut expected = "user";
    for (i, m) in e.messages.iter().enumerate() {
        ensure!(!m.content.trim().is_empty(), "Message {} vide", i + 1);
        ensure!(
            m.content.len() <= 32768,
            "Message {} trop long (32 Ko maximum)",
            i + 1
        );
        if i == 0 && m.role == "system" {
            continue;
        }
        ensure!(
            m.role == expected,
            "Message {} : rôle {} attendu",
            i + 1,
            expected
        );
        expected = if expected == "user" {
            "assistant"
        } else {
            "user"
        };
    }
    ensure!(
        e.group
            .as_ref()
            .is_none_or(|g| !g.trim().is_empty() && g.len() <= 256),
        "Groupe vide ou trop long"
    );
    Ok(())
}

pub fn validate(input: &str, seed: u64) -> Dataset {
    let mut d = Dataset {
        sha256: hash(input.as_bytes()),
        train: vec![],
        validation: vec![],
        test: vec![],
        errors: vec![],
        total: 0,
    };
    let mut seen = HashSet::new();
    let mut groups: BTreeMap<String, Vec<Example>> = BTreeMap::new();
    for (i, line) in input.lines().enumerate() {
        d.total += 1;
        let parsed = (|| -> Result<Example> {
            ensure!(!line.trim().is_empty(), "Ligne vide");
            let e: Example = serde_json::from_str(line)?;
            check(&e)?;
            let normalized: Vec<_> = e
                .messages
                .iter()
                .map(|m| (&m.role, m.content.trim()))
                .collect();
            let fingerprint = hash(&serde_json::to_vec(&normalized)?);
            ensure!(
                seen.insert(fingerprint),
                "Conversation en doublon, même si le groupe diffère"
            );
            Ok(e)
        })();
        match parsed {
            Ok(e) => {
                // Identical prompts always stay together, even with different completions.
                let prompt: Vec<_> = e.messages[..e.messages.len() - 1]
                    .iter()
                    .map(|m| (&m.role, m.content.trim()))
                    .collect();
                let key = e
                    .group
                    .clone()
                    .unwrap_or_else(|| hash(&serde_json::to_vec(&prompt).unwrap()));
                groups.entry(key).or_default().push(e);
            }
            Err(err) => d.errors.push(Issue {
                line: i + 1,
                message: err.to_string(),
            }),
        }
    }
    // Merge explicit groups connected by identical prompts to prevent cross-partition leaks.
    loop {
        let mut prompts = BTreeMap::new();
        let mut merge = None;
        'outer: for (key, examples) in &groups {
            for e in examples {
                let p: Vec<_> = e.messages[..e.messages.len() - 1]
                    .iter()
                    .map(|m| (&m.role, m.content.trim()))
                    .collect();
                let h = hash(&serde_json::to_vec(&p).unwrap());
                if let Some(other) = prompts.insert(h, key.clone())
                    && other != *key
                {
                    merge = Some((other, key.clone()));
                    break 'outer;
                }
            }
        }
        match merge {
            Some((a, b)) => {
                let values = groups.remove(&b).unwrap();
                groups.get_mut(&a).unwrap().extend(values);
            }
            None => break,
        }
    }
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by_key(|(key, _)| hash(format!("{seed}:{key}").as_bytes()));
    if groups.len() < 3 {
        d.errors.push(Issue {
            line: 0,
            message:
                "Au moins 3 groupes indépendants sont nécessaires pour train / validation / test"
                    .into(),
        });
    }
    let held = (groups.len() / 10).max(1);
    for (i, (_, rows)) in groups.into_iter().enumerate() {
        if i < held {
            d.test.extend(rows);
        } else if i < 2 * held {
            d.validation.extend(rows);
        } else {
            d.train.extend(rows);
        }
    }
    if d.total == 0 {
        d.errors.push(Issue {
            line: 0,
            message: "Fichier vide".into(),
        });
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(prompt: &str, answer: &str, group: &str) -> String {
        serde_json::json!({"messages":[{"role":"user","content":prompt},{"role":"assistant","content":answer}],"group":group}).to_string()
    }
    #[test]
    fn partitions_are_reproducible_and_grouped() {
        let input = (0..20)
            .map(|i| row(&format!("q{i}"), "oui", &format!("g{}", i / 2)))
            .collect::<Vec<_>>()
            .join("\n");
        let a = validate(&input, 42);
        let b = validate(&input, 42);
        assert!(a.ready());
        assert_eq!(
            serde_json::to_string(&a).unwrap(),
            serde_json::to_string(&b).unwrap()
        );
        let sets: Vec<HashSet<_>> = [&a.train, &a.validation, &a.test]
            .iter()
            .map(|s| s.iter().map(|e| e.group.clone()).collect())
            .collect();
        assert!(
            sets[0].is_disjoint(&sets[1])
                && sets[0].is_disjoint(&sets[2])
                && sets[1].is_disjoint(&sets[2])
        );
    }
    #[test]
    fn invalid_rows_and_duplicates_are_explained() {
        let r = row("a", "b", "a");
        let d = validate(&format!("{r}\n{{bad\n{}", row("a", "b", "other")), 42);
        assert!(d.errors.iter().any(|e| e.line == 2));
        assert!(
            d.errors
                .iter()
                .any(|e| e.line == 3 && e.message.contains("doublon"))
        );
        assert!(!d.ready());
    }
    #[test]
    fn prompt_links_merge_explicit_groups() {
        let input = [
            row("same", "a", "g1"),
            row("same", "b", "g2"),
            row("third", "c", "g3"),
            row("fourth", "d", "g4"),
        ]
        .join("\n");
        let d = validate(&input, 42);
        assert!(d.ready());
        assert!(
            [d.train, d.validation, d.test].iter().any(|s| s
                .iter()
                .filter(|e| e.messages[0].content == "same")
                .count()
                == 2)
        );
    }
}
