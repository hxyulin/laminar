//! Version 30 finds the parts of a template and resolves codec parameters and
//! paths. Positions refer to the caller's original slice.

use laminar_core::lang::parser::{
    AssemblyDecision as D, AssemblyRequest as R, AttributeAction, CodecMember, CodecParam,
    CodecPath, CodecPathForm as Form, CodecScope, DocSource, TemplateAttribute, TemplateParams,
    TemplatePlan,
};

use super::{ParseError, START, WordExecutable, encode, invalid, validate_identifier};

impl WordExecutable {
    /// Find template parts, codec parameters and paths, or an associated constant.
    pub fn plan_assembly(&self, request: R<'_>) -> Result<D, ParseError> {
        let input = match request {
            R::Template(tokens, doc) => {
                encode(&[255, 83, 0, u8::from(doc == DocSource::Export)], tokens)?
            }
            R::Params(tokens, scope) => {
                let mut prefix = vec![255, 83, 1];
                counts(&mut prefix, scope, [0, 0])?;
                names(&mut prefix, scope_names(scope))?;
                encode(&prefix, tokens)?
            }
            R::Paths {
                tokens,
                scope,
                methods,
                buffers,
            } => {
                let mut prefix = vec![255, 83, 2];
                counts(&mut prefix, scope, [methods.len(), buffers.len()])?;
                for method in methods {
                    word(&mut prefix, method.params)?;
                }
                for buffer in buffers {
                    word(&mut prefix, buffer.companions)?;
                }
                names(&mut prefix, scope_names(scope))?;
                names(&mut prefix, methods.iter().flat_map(|m| [m.codec, m.name]))?;
                names(&mut prefix, buffers.iter().flat_map(|b| [b.name, b.codec]))?;
                encode(&prefix, tokens)?
            }
            R::Member(name) => {
                let mut prefix = vec![255, 83, 3];
                names(&mut prefix, [name])?;
                encode(&prefix, &[])?
            }
        };
        let reply = self.run_parser(&input)?;
        let decision = match (request, reply.as_slice()) {
            (R::Template(..), [30, 0, 0, keyword]) => D::NotTemplate(*keyword as usize),
            (R::Template(..), [30, 0, payload @ ..]) => template(payload)?,
            (R::Params(..), [30, 1, payload @ ..]) => params(payload)?,
            (R::Paths { .. }, [30, 2, payload @ ..]) => paths(payload)?,
            (R::Member(_), [30, 3, member]) => D::Member(match member {
                0 => None,
                1 => Some(CodecMember::Storage),
                2 => Some(CodecMember::GroupSize),
                3 => Some(CodecMember::ElemsPerWord),
                4 => Some(CodecMember::NumCompanions),
                _ => return Err(invalid("invalid codec constant")),
            }),
            _ => return Err(invalid("invalid template assembly header")),
        };
        if decision.fits(&request) {
            Ok(decision)
        } else {
            Err(invalid("template assembly does not fit its tokens"))
        }
    }
}

fn word(input: &mut Vec<u8>, value: usize) -> Result<(), ParseError> {
    let value = u32::try_from(value).map_err(|_| invalid("too many codec definitions"))?;
    input.extend(value.to_le_bytes());
    Ok(())
}

fn counts(
    input: &mut Vec<u8>,
    scope: CodecScope<'_>,
    [methods, buffers]: [usize; 2],
) -> Result<(), ParseError> {
    for count in [scope.codecs.len(), scope.aliases.len(), methods, buffers] {
        word(input, count)?;
    }
    Ok(())
}

fn scope_names(scope: CodecScope<'_>) -> impl Iterator<Item = &str> {
    let aliases = scope
        .aliases
        .iter()
        .flat_map(|&(name, codec)| [name, codec]);
    scope.codecs.iter().copied().chain(aliases)
}

fn names<'a>(
    input: &mut Vec<u8>,
    names: impl IntoIterator<Item = &'a str>,
) -> Result<(), ParseError> {
    for name in names {
        validate_identifier(name, START)?;
        input.push(1);
        input.extend_from_slice(name.as_bytes());
        input.push(0);
    }
    Ok(())
}

fn template(payload: &[u32]) -> Result<D, ParseError> {
    let [result, keyword, open, close, attributes @ ..] = payload else {
        return Err(invalid("invalid template header"));
    };
    let open = *open as usize;
    let params = match (result, close) {
        (1, 0) => TemplateParams::Absent(open),
        (2, close) => TemplateParams::List {
            open,
            close: *close as usize,
        },
        (3, 0) => TemplateParams::Unterminated(open),
        _ => return Err(invalid("invalid template parameter list")),
    };
    let (attributes, []) = attributes.as_chunks::<2>() else {
        return Err(invalid("invalid template attribute count"));
    };
    let attributes = attributes
        .iter()
        .map(|&[end, drop]| {
            let action = match drop {
                0 => AttributeAction::Keep,
                1 => AttributeAction::Drop,
                _ => return Err(invalid("invalid template attribute action")),
            };
            Ok(TemplateAttribute {
                end: end as usize,
                action,
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(D::Template(TemplatePlan {
        attributes,
        keyword: *keyword as usize,
        params,
    }))
}

fn params(payload: &[u32]) -> Result<D, ParseError> {
    let (entries, []) = payload.as_chunks::<4>() else {
        return Err(invalid("invalid codec parameter count"));
    };
    let entries = entries
        .iter()
        .map(|&[start, end, colon, codec]| {
            let codec = match (colon, codec.checked_sub(1)) {
                (0, None) => None,
                (_, Some(codec)) => Some((colon as usize, codec as usize)),
                _ => return Err(invalid("invalid codec parameter")),
            };
            Ok(CodecParam {
                tokens: start as usize..end as usize,
                codec,
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(D::Params(entries))
}

fn paths(mut payload: &[u32]) -> Result<D, ParseError> {
    let mut plan = Vec::new();
    while let [at, codec, form, close, companions, count, rest @ ..] = payload {
        let Some((args, rest)) = (*count as usize)
            .checked_mul(2)
            .and_then(|len| rest.split_at_checked(len))
        else {
            return Err(invalid("invalid codec argument count"));
        };
        let form = match (form, close, companions, args) {
            (0, 0, 0, []) => Form::Constant,
            (1, close, 0 | 1, args) => Form::Call {
                close: *close as usize,
                args: args
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&[start, end]| start as usize..end as usize)
                    .collect(),
                companions: *companions == 1,
            },
            (2, 0, 0, []) => Form::MissingMethod,
            (3, 0, 0, []) => Form::Unterminated,
            _ => return Err(invalid("invalid codec path form")),
        };
        plan.push(CodecPath {
            at: *at as usize,
            codec: codec
                .checked_sub(1)
                .ok_or_else(|| invalid("invalid codec index"))? as usize,
            form,
        });
        payload = rest;
    }
    if !payload.is_empty() {
        return Err(invalid("invalid codec path count"));
    }
    Ok(D::Paths(plan))
}
