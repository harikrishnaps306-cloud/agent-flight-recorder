//! Automatic minimal reproducible regression fixture exporter.

use crate::schema::RegressionFixture;
use anyhow::Result;
use std::fs;
use std::path::{Path, PathBuf};

pub fn export_fixture(fixtures_dir: &Path, fixture: &RegressionFixture) -> Result<PathBuf> {
    fs::create_dir_all(fixtures_dir)?;
    let path = fixtures_dir.join(format!("{}.json", fixture.fixture_id));
    let text = serde_json::to_string_pretty(fixture)?;
    fs::write(&path, text)?;
    Ok(path)
}
