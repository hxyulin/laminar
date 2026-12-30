//! Compose source bytes without interpreting module syntax. Instruction offsets
//! always refer to the combined text, even after export to a host plan.
use anyhow::{Context as _, Error};
use clap::ArgMatches;
use laminar_core::lang::ParseError;
use std::{
    fs,
    path::{Path, PathBuf},
};

struct Start<'a> {
    path: &'a Path,
    byte: usize,
    line: usize,
}

pub(super) struct Modules<'a> {
    starts: Vec<Start<'a>>,
    end: usize,
}

pub(super) fn read<'a>(file: &Path, args: &'a ArgMatches) -> anyhow::Result<(String, Modules<'a>)> {
    let mut text = fs::read_to_string(file).with_context(|| file.display().to_string())?;
    let mut starts = Vec::new();
    if let Some(paths) = args.get_many::<PathBuf>("module") {
        let mut line = 1;
        let mut last = 0;
        for path in paths {
            text.push('\n');
            line += text[last..].split_terminator('\n').count();
            last = text.len();
            starts.push(Start {
                path,
                byte: last,
                line,
            });
            text.push_str(&fs::read_to_string(path).with_context(|| path.display().to_string())?);
        }
    }
    let end = text.len();
    Ok((text, Modules { starts, end }))
}

impl Modules<'_> {
    pub(super) fn parse_error(&self, err: Error) -> Error {
        if let Some(parse) = err.downcast_ref::<ParseError>()
            && let Some(start) = self.starts.iter().rev().find(|s| s.line <= parse.span.line)
        {
            return anyhow::anyhow!(
                "{}:{}:{}: {}",
                start.path.display(),
                parse.span.line - start.line + 1,
                parse.span.col,
                parse.message
            );
        }
        err
    }

    // The VM distinguishes an offset in the compiler's input from the
    // instruction that raised the error. Only one names our source at a time.
    pub(super) fn compiler_error(&self, message: String) -> Error {
        let byte = message
            .split_once(" failed at source byte ")
            .and_then(|(_, rest)| rest.split_once(" at program byte "))
            .and_then(|(byte, _)| byte.parse().ok());
        self.locate(Error::msg(message), byte)
    }

    pub(super) fn runtime_error(&self, err: Error) -> Error {
        if self.starts.is_empty() {
            return err;
        }
        let byte = err
            .root_cause()
            .to_string()
            .rsplit_once(" at program byte ")
            .and_then(|(_, byte)| byte.parse().ok());
        self.locate(err, byte)
    }

    fn locate(&self, err: Error, byte: Option<usize>) -> Error {
        if let Some(byte) = byte
            && byte <= self.end
            && let Some(start) = self.starts.iter().rev().find(|s| s.byte <= byte)
        {
            return err.context(format!(
                "{} at byte {}",
                start.path.display(),
                byte - start.byte
            ));
        }
        err
    }
}
