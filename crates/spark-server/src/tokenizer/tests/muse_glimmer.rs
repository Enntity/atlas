// SPDX-License-Identifier: AGPL-3.0-only

//! Local-only check for the published Muse Glimmer chat template.
//!
//! The checkpoint's template uses HF `{% generation %}` blocks, `namespace`,
//! `tojson`, and `raise_exception`. This test exercises the same minijinja
//! path the server uses when `/tmp/glimmer-meta` has the published files.

use std::path::Path;

use super::*;

#[test]
fn renders_published_muse_template_when_present() {
    let dir = Path::new("/tmp/glimmer-meta");
    if !dir.join("tokenizer.json").exists() || !dir.join("chat_template.jinja").exists() {
        return;
    }
    let tok =
        ChatTokenizer::from_model_dir(dir, 200001, true, "muse_glimmer", "", None, false, false)
            .expect("load Muse tokenizer");
    let messages = vec![json!({"role": "user", "content": "Say hello."})];
    let ids = tok
        .apply_chat_template_jinja_with_effort(&messages, None, true, false, Some("xhigh"), None)
        .expect("render Muse template");
    assert!(!ids.is_empty());
    let text = tok.decode(&ids).unwrap();
    assert!(text.contains("Reasoning strength: 512."), "{text}");
    assert!(text.ends_with("<|start|>assistant"), "{text}");
}
