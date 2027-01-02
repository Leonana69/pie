use super::*;
use crate::ToolCall;
use inferlet::pieces::Mark;

/// A conversation with tools, a call and its result, as the release's
/// template writes it (rendered from its `chat_template.jinja`): the
/// request's text escaped, the system's effort spelled as the strength
/// that stands for the request's.
#[test]
fn a_conversation_is_written_as_the_release_writes_it() {
    // 2034-11-25.
    let text = write(&conversation(), 2_048_025_600, &Media::default())
        .unwrap()
        .text();
    assert_eq!(text, WANT);
}

/// Spark Open's template (the release's model page has it) writes the same
/// conversation so, a request's `<audio>` broken too.
#[test]
fn spark_writes_it_as_its_own_release_does() {
    let mut req = conversation();
    req.messages[1] = Message::text(Role::User, "Weather in Paris & <audio>?");
    let text = write_spark(&req, 2_048_025_600, &Media::default())
        .unwrap()
        .text();
    let (constraints, rest) = (
        WANT.find("\n\nTool Use").unwrap(),
        "\n\nUse the appropriate",
    );
    let want = [&WANT[..constraints], &WANT[WANT.find(rest).unwrap()..]].concat();
    let want = (want.replace(GLIMMER15.model, SPARK.model))
        .replace(GLIMMER15.cutoff, "2026-01-04")
        .replace(
            "like the following:",
            "like the following as part of your reply to the user:",
        )
        .replace("< |Rome|>", "< audio>");
    assert_eq!(text, want);
}

/// A picture and a clip stand in a message where they were sent.
#[test]
fn a_message_s_media_stand_in_its_order() {
    let mut m = Message::text(Role::User, "a");
    m.push_clip(crate::image::Picture::Bytes(vec![0]));
    m.push_image(vec![0]);
    let span = |tokens: &[u32]| {
        vec![vec![Span {
            tokens: tokens.to_vec(),
            run: 0,
        }]]
    };
    let media = Media {
        pictures: span(&[7, 7]),
        clips: span(&[9]),
    };
    let mut p = Pieces::new();
    content(&SPARK, &mut p, &m, &media, 0);
    let bytes = |run: &[(Mark, &str)]| -> Vec<u32> {
        (run.iter().flat_map(|(_, text)| text.bytes()).map(u32::from)).collect()
    };
    assert_eq!(p.encode(bytes).tokens, [97, 9, 7, 7]);
}

fn read_reply(reply: &str, spark: bool, tools: Vec<String>) -> (String, String, CallList) {
    use super::demux::{Demux, Event, Marks};
    const MARKS: [&str; 3] = ["<|start|>", "<|message|>", "<|eom|>"];
    let bytes = |token: u32| match token.checked_sub(256) {
        Some(mark) => MARKS[mark as usize].as_bytes().to_vec(),
        None => vec![token as u8],
    };
    let marks = Marks {
        start: 256,
        message: 257,
        eom: 258,
    };
    let mut demux = Demux::new(bytes, marks, tools, false).spark(spark);
    let (mut events, mut rest) = (Vec::new(), reply);
    while !rest.is_empty() {
        let mark = MARKS.iter().position(|mark| rest.starts_with(mark));
        let token = mark.map_or(u32::from(rest.as_bytes()[0]), |mark| 256 + mark as u32);
        rest = &rest[mark.map_or(1, |mark| MARKS[mark].len())..];
        events.extend(demux.feed(token));
    }
    events.extend(demux.finish(true));
    let (mut reasoning, mut text, mut calls) = (String::new(), String::new(), Vec::new());
    for event in events {
        match event {
            Event::Reasoning(said) => reasoning += &said,
            Event::Text(said) => text += &said,
            Event::ToolCall { name, arguments } => calls.push((name, arguments)),
            Event::ReasoningEnd => {}
        }
    }
    (reasoning, text, calls)
}

/// What Spark writes, read by whom each message names: no one is reasoning,
/// the `developer`'s is dropped, and one it leaves with no mark ends where
/// the next one's header begins.
#[test]
fn a_spark_reply_is_read_by_its_recipients() {
    let said = |reasoning: &str, text: &str| (reasoning.to_string(), text.to_string(), vec![]);
    let call = "<|message|><atem:function_calls>\n<atem:invoke name=\"now\">\n</atem:invoke>\n\
                </atem:function_calls>";
    for (reply, want) in [
        (
            " to=self<|message|>Not to=me.<|eom|><|start|>assistant to=user<|message|>At it".into(),
            said("Not to=me.", "At it"),
        ),
        (
            "<|message|>Hm.<|eom|><|start|>assistant to=developer<|message|>so<|eom|><|start|>\
             assistant to=commentary<|message|>Wait.<|eom|>"
                .into(),
            said("Hm.", "Wait."),
        ),
        (
            " to=self<|message|>Think. to=user<|message|>Done.".into(),
            said("Think. ", "Done."),
        ),
        (
            format!(" to=self<|message|>The time. to=now{call}"),
            said(&format!("The time. to=now{call}"), ""),
        ),
        (
            " to=self<|message|>Think. to=developer<|message|>Hidden. to=user<|message|>Done."
                .into(),
            said("Think. ", "Done."),
        ),
    ] as [(String, _); 5]
    {
        assert_eq!(read_reply(&reply, true, vec!["{}".into()]), want, "{reply}");
    }
}

/// The reasoning quotes a header and an example, before making its actual call.
#[test]
fn a_quoted_tool_header_stays_in_reasoning() {
    let reasoning = r#"Call lookup_code exactly once with this JSON: {"yes": true, "no": false, "empty": null, "city": "Oslo", "nested": {"code": "A"}}

We need to call lookup_code exactly once with this JSON. The function lookup_code has parameters: yes boolean, no boolean, empty null?, city string, nested object.

We need to call lookup_code exactly once with this JSON. So we need to invoke lookup_code with yes=true, no=false, empty=null, city="Oslo", nested={"code":"A"}.

The tool description: Return the parcel number

We just need to call it. Probably output the function call.

We must follow format. The example shows to=example_tool_name.example_function_name

We need to call lookup_code. So:

to=lookup_code<|message|>... ?

Parameters: yes, no, empty, city, nested

yes true
no false
empty null
city Oslo
nested {"code":"A"}

We need to ensure JSON format. Probably:

<atem:function_calls>
<atem:invoke name="lookup_code">
<atem:parameter name="yes">true</atem:parameter>
<atem:parameter name="no">false</atem:parameter>
<atem:parameter name="empty">null</atem:parameter>
<atem:parameter name="city">Oslo</atem:parameter>
<atem:parameter name="nested">{"code": "A"}</atem:parameter>
</atem:invoke>
</atem:function_calls>

The schema says empty type null. Might need empty as null. Could be empty: null.

Make sure exactly once.

Probably just call.

No extra text? The instruction says Call lookup_code exactly once with this JSON. Might be just do the call. Possibly no extra commentary. Safer to just output the function call.

We should not add extra text. Might be okay to add minimal.

I'll output the function call."#;
    let tool = r#"{"type":"function","function":{"name":"lookup_code","description":"Return the parcel number","parameters":{"type":"object","properties":{"yes":{"type":"boolean"},"no":{"type":"boolean"},"empty":{"type":"null"},"city":{"type":"string"},"nested":{"type":"object"}},"required":["yes","no","empty","city","nested"]}}}"#;
    let open = "<atem:function_calls>";
    let close = "</atem:function_calls>";
    let (_, example) = reasoning.split_once(open).unwrap();
    let (example, _) = example.split_once(close).unwrap();
    let call = format!("{open}{example}{close}");
    let reply = format!(
        " to=self<|message|>{reasoning}<|eom|><|start|>assistant to=lookup_code<|message|>{call}"
    );
    let (thought, text, calls) = read_reply(&reply, false, vec![tool.into()]);
    assert_eq!(thought, reasoning);
    assert!(text.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "lookup_code");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].1).unwrap(),
        serde_json::json!({"yes": true, "no": false, "empty": null, "city": "Oslo", "nested": {"code": "A"}})
    );
}

fn conversation() -> ChatRequest {
    let tools = [
        r#"{"type": "function", "function": {"name": "get_weather", "description": "Weather <|x|> now.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#,
        r#"{"type": "function", "function": {"name": "ping", "parameters": {}}}"#,
    ];
    let mut req = ChatRequest::new(vec![
        Message::text(Role::System, "Be brief. Reasoning effort: high."),
        Message::text(Role::User, "Weather in Paris & <|Rome|>?"),
        Message {
            reasoning: Some("Look it up.".into()),
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "get_weather".into(),
                arguments: r#"{"city": "Paris \"FR\"", "days": [1, 2], "live": true}"#.into(),
            }],
            ..Message::text(Role::Assistant, "Checking.")
        },
        Message {
            tool_call_id: Some("c1".into()),
            ..Message::text(Role::Tool, "Sunny")
        },
        Message::text(Role::Assistant, "It is sunny."),
        Message::text(Role::User, "Thanks"),
    ]);
    req.tools = tools.iter().map(|t| (*t).to_string()).collect();
    req.effort = Some(Effort::Medium);
    req
}

const WANT: &str = r#"<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs

Knowledge cutoff: 2026-02-28.

Current date: 2034-11-25.

Be brief. Reasoning strength: high.

In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas
{"name": "get_weather", "description": "Weather < |x|> now.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}}
{"name": "ping", "description": "", "parameters": {"type": "object", "properties": {}, "additionalProperties": false}}

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.

Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
- "tool" or "[tool name]": the name of the tool to call.
- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.

# Valid recipients: "self", "commentary", "[func_name] (e.g., get_weather)", "user".<|eot|><|start|>user<|message|>Weather in Paris & < |Rome|>?<|eot|><|start|>assistant to=self<|message|>Look it up.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>
<atem:invoke name="get_weather">
<atem:parameter name="city">Paris "FR"</atem:parameter>
<atem:parameter name="days">[1, 2]</atem:parameter>
<atem:parameter name="live">true</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|><|start|>tool get_weather<|message|><tool_output name="get_weather">
Sunny
</tool_output><|eot|><|start|>assistant to=user<|message|>It is sunny.<|eot|><|start|>user<|message|>Thanks<|eot|><|start|>assistant"#;
