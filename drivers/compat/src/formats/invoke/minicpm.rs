//! MiniCPM5's template: ChatML turns after a `<s>`, each past assistant turn
//! with a thinking block, and calls as `<function>` elements whose tags are
//! special tokens.

use crate::{ChatRequest, Message, Role, Splits, Thinking};
use inferlet::pieces::Pieces;

use super::calls::{CDATA, CDATA_END, Shape, definition, spelled};
use crate::tools::schema::arguments;

/// What a user writes to turn thinking on or off, tokens of their own.
const SWITCHES: [&str; 2] = ["/think", "/no_think"];
pub const CALLS: &str = FUNCTION;
pub const SHAPE: Shape = Shape {
    call: "<function name=\"",
    call_end: FUNCTION_END,
    argument: "<param name=\"",
    argument_end: PARAM_END,
    lines: false,
};

/// The tags' tokens.
pub const FUNCTION: &str = "<function";
pub const FUNCTION_END: &str = "</function>";
pub const PARAM: &str = "<param";
pub const PARAM_END: &str = "</param>";

pub const BOS: &str = "<s>";
const END: &str = "<|im_end|>\n";
/// Where a system message says its tools go.
const TOOLS_HERE: &str = "<tool_def_sep>";
const TOOLS_HEAD: &str = "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

pub fn write(req: &ChatRequest) -> Result<Pieces, String> {
    let mut p = Pieces::new();
    let (system, rest) = super::split_system(req);
    open(&mut p, system, &req.tools);
    for (at, m) in rest.iter().enumerate() {
        match m.role {
            Role::System => system_turn(&mut p, &m.content),
            Role::User => user(&mut p, &m.content),
            Role::Assistant => assistant_turn(&mut p, m, Splits::Unstated)?,
            Role::Tool => result(
                &mut p,
                &m.content,
                at == 0 || rest[at - 1].role != Role::Tool,
                rest.get(at + 1).is_none_or(|next| next.role != Role::Tool),
            ),
        }
    }
    cue(&mut p, req.thinking != Thinking::Disabled);
    Ok(p)
}

pub fn open(p: &mut Pieces, system: Option<&str>, tools: &[String]) {
    p.control(BOS);
    if system.is_some() || !tools.is_empty() {
        p.control("<|im_start|>system\n");
        let definitions = |p: &mut Pieces| {
            p.control(TOOLS_HEAD);
            for tool in tools {
                p.control("\n").data(&definition(tool));
            }
            p.control(TOOLS_TAIL);
        };
        match system {
            Some(system) if tools.is_empty() => {
                p.data(system);
            }
            Some(system) if system.contains(TOOLS_HERE) => {
                for (at, part) in system.split(TOOLS_HERE).enumerate() {
                    if at > 0 {
                        definitions(p);
                    }
                    p.data(part);
                }
            }
            Some(system) => {
                p.data(system).control("\n\n");
                definitions(p);
            }
            None => definitions(p),
        }
        p.control(END).close();
    }
}

fn system_turn(p: &mut Pieces, text: &str) {
    p.control("<|im_start|>system\n")
        .data(text)
        .control(END)
        .close();
}

pub fn user(p: &mut Pieces, text: &str) {
    p.control("<|im_start|>user\n")
        .user(text, &SWITCHES)
        .control(END)
        .close();
}

/// The caller marks the first and last results of this consecutive result run.
pub fn result(p: &mut Pieces, text: &str, first: bool, last: bool) {
    if first {
        p.control("<|im_start|>user");
    }
    p.control("\n<tool_response>\n")
        .data(text)
        .control("\n</tool_response>");
    if last {
        p.control(END).close();
    }
}

pub fn cue(p: &mut Pieces, thinking: bool) {
    p.control("<|im_start|>assistant\n<think>\n");
    if !thinking {
        p.control("\n</think>\n\n");
    }
}

/// The caller chooses whether to read thinking markers from the answer or keep it literal.
/// Past reasoning is always retained.
pub fn assistant_turn(p: &mut Pieces, m: &Message, splits: Splits) -> Result<(), String> {
    let (reasoning, content) = m
        .inline(splits, "<think>", "</think>")
        .map_or((m.thought(), m.content.as_str()), |(thought, answer)| {
            (thought.trim_matches('\n'), answer.trim_start_matches('\n'))
        });
    p.control("<|im_start|>assistant\n");
    if splits != Splits::Never
        && reasoning.is_empty()
        && (content.contains("<think>") || content.contains("</think>"))
    {
        p.data(content);
    } else {
        p.control("<think>\n")
            .data(reasoning.trim_matches('\n'))
            .control("\n</think>\n\n")
            .data(content.trim_start_matches('\n'));
    }
    for (at, call) in m.tool_calls.iter().enumerate() {
        if at > 0 || !content.is_empty() {
            p.control("\n");
        }
        p.control("<function name=\"")
            .data(&call.name)
            .control("\">");
        for (key, value) in &arguments(&call.name, &call.arguments)? {
            p.control("<param name=\"").data(key).control("\">");
            let value = spelled(value);
            if value.contains(['<', '&', '\n']) {
                p.control(CDATA).data(&value).control(CDATA_END);
            } else {
                p.data(&value);
            }
            p.control(PARAM_END);
        }
        p.control(FUNCTION_END);
    }
    p.control(END).close();
    Ok(())
}
