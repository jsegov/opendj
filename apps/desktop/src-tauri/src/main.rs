//! `OpenDJ` desktop application binary entry point.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::process::ExitCode;

fn main() -> ExitCode {
    if let Err(err) = opendj_desktop::run() {
        eprintln!("OpenDJ desktop error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
