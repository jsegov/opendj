#![allow(unused_crate_dependencies)]
//! Offline hill-climbing evaluation CLI (`opendj_eval`) for `opendj-ai`.
//!
//! Usage:
//! ```text
//! opendj_eval [--suite <path>] [--out <path>] [--mock] [--provider <name>] [--model <name>]
//! ```

use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::sync::Arc;

use opendj_ai::eval::{
    EvalSuiteRunner, OfflineHeuristicJudge, builtin_mock_eval_suite, load_eval_suite_from_path,
};
use opendj_core::AiProviderKind;

const HELP_TEXT: &str = "\
opendj_eval — Offline Set IDE acoustic & musicality eval suite runner

USAGE:
    opendj_eval [OPTIONS]

OPTIONS:
    --suite <PATH>      Path to JSON or JSONL golden eval suite file
                        (defaults to built-in golden suite when --mock is set)
    --out <PATH>        Write versioned EvalScorecard JSON to PATH (stdout if omitted)
    --mock              Run in zero-network deterministic mock mode
    --provider <NAME>   Provider label for scorecard metadata (default: mock)
    --model <NAME>      Model label for scorecard metadata (default: mock-gemini-2.5-pro)
    -h, --help          Show this help message and exit
";

struct CliArgs {
    suite: Option<PathBuf>,
    out: Option<PathBuf>,
    mock: bool,
    provider: AiProviderKind,
    model: String,
    help: bool,
}

fn parse_args() -> std::result::Result<CliArgs, String> {
    let mut args = env::args().skip(1);
    let mut parsed = CliArgs {
        suite: None,
        out: None,
        mock: false,
        provider: AiProviderKind::Mock,
        model: "mock-gemini-2.5-pro".to_owned(),
        help: false,
    };

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "-h" | "--help" => {
                parsed.help = true;
                return Ok(parsed);
            }
            "--mock" => {
                parsed.mock = true;
            }
            "--suite" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--suite requires a file path".to_owned())?;
                parsed.suite = Some(PathBuf::from(val));
            }
            "--out" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--out requires an output file path".to_owned())?;
                parsed.out = Some(PathBuf::from(val));
            }
            "--provider" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--provider requires a provider name".to_owned())?;
                parsed.provider = AiProviderKind::from_str(&val)
                    .map_err(|err| format!("invalid --provider '{val}': {err}"))?;
            }
            "--model" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--model requires a model name".to_owned())?;
                parsed.model = val;
            }
            unknown => {
                return Err(format!("unrecognized argument '{unknown}' (try --help)"));
            }
        }
    }

    Ok(parsed)
}

#[tokio::main]
async fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            let _ = writeln!(io::stderr(), "error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    if args.help {
        let _ = write!(io::stdout(), "{HELP_TEXT}");
        return ExitCode::SUCCESS;
    }

    let cases = match &args.suite {
        Some(path) => match load_eval_suite_from_path(path) {
            Ok(c) => c,
            Err(err) => {
                let _ = writeln!(io::stderr(), "error loading suite: {err}");
                return ExitCode::FAILURE;
            }
        },
        None if args.mock => builtin_mock_eval_suite(),
        None => {
            let _ = writeln!(
                io::stderr(),
                "error: pass --suite <path> or --mock to run the built-in golden suite (see --help)"
            );
            return ExitCode::FAILURE;
        }
    };

    let suite_name = args
        .suite
        .as_ref()
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .map_or_else(|| "builtin_mock_golden_suite".to_owned(), str::to_owned);

    let runner = EvalSuiteRunner::new(
        suite_name,
        args.provider,
        args.model,
        Arc::new(OfflineHeuristicJudge),
    );

    let scorecard = match runner.run_suite(&cases).await {
        Ok(card) => card,
        Err(err) => {
            let _ = writeln!(io::stderr(), "error running eval suite: {err}");
            return ExitCode::FAILURE;
        }
    };

    let json = match serde_json::to_string_pretty(&scorecard) {
        Ok(s) => s,
        Err(err) => {
            let _ = writeln!(io::stderr(), "error serializing scorecard: {err}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(out_path) = args.out {
        if let Err(err) = std::fs::write(&out_path, format!("{json}\n")) {
            let _ = writeln!(
                io::stderr(),
                "error writing scorecard to '{}': {err}",
                out_path.display()
            );
            return ExitCode::FAILURE;
        }
    } else {
        let _ = writeln!(io::stdout(), "{json}");
    }

    if scorecard.passed_cases == scorecard.total_cases {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
