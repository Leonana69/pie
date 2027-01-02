use compat::formats::{
    harmony, inkling, inst,
    invoke::{gigachat, minicpm},
    llama, turns,
};
use compat::{ChatRequest, Message, Role, Splits, Thinking};
use inferlet::pieces::Pieces;
use serde_json::{Value, json};

#[test]
fn the_shared_turns_write_the_whole_conversation() {
    let model = Message::text(Role::Assistant, "Answer.");
    let req = ChatRequest::new(vec![model.clone()]);
    let encode = |p: &Pieces| p.try_encode(marked::encode).unwrap();
    let args = Value::Null;
    for format in [
        "llama31",
        "mistral_small_3p1",
        "phi4",
        "gigachat",
        "minicpm",
        "inkling2",
        "harmony",
    ] {
        let mut p = Pieces::new();
        let meta = json!({"format":format});
        let whole = match format {
            "llama31" => {
                let v = llama::Variant::stated(&meta, &args).unwrap();
                v.open(&mut p, None, &[], 0);
                v.turn(&mut p, &model, &[], &[]).unwrap();
                v.cue(&mut p);
                v.write(&req, 0, &[]).unwrap()
            }
            "mistral_small_3p1" => {
                let v = inst::Variant::stated(&meta, &json!({"tools":false})).unwrap();
                v.open(&mut p, None, 0).unwrap();
                v.assistant(&mut p, &model.content);
                v.cue(&mut p);
                v.write(&req, 0, &[]).unwrap()
            }
            "phi4" => {
                let v = turns::Template::stated(&meta, &args).unwrap().chat.unwrap();
                v.open(&mut p, None);
                v.turn(&mut p, model.role, &model.content);
                v.cue(&mut p);
                v.write(&req, |_, _, _| unreachable!()).unwrap()
            }
            "gigachat" => {
                gigachat::open(&mut p, None, &[]).unwrap();
                gigachat::assistant_turn(&mut p, &model, true, Splits::Always).unwrap();
                p.close();
                gigachat::write(&req).unwrap()
            }
            "minicpm" => {
                minicpm::open(&mut p, None, &[]);
                minicpm::assistant_turn(&mut p, &model, Splits::Unstated).unwrap();
                minicpm::cue(&mut p, true);
                minicpm::write(&req).unwrap()
            }
            "inkling2" => {
                let v = inkling::Format::stated(&meta, &args).unwrap();
                v.open(&mut p, None, &[]);
                v.effort_for(&mut p, None, false, Thinking::ModelDefault);
                v.assistant(&mut p, &model).unwrap();
                inkling::Format::write_cue(&mut p, v.cue_for(true, false));
                v.write(&req, &[], &[]).unwrap()
            }
            _ => {
                harmony::open(&mut p, "", &[], None, 0).unwrap();
                harmony::assistant(&mut p, &model, false, Splits::Always).unwrap();
                harmony::cue(&mut p);
                harmony::write(&req, 0).unwrap()
            }
        };
        assert_eq!(encode(&p), encode(&whole), "{format}");
    }
}
