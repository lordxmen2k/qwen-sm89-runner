//! The chat prompt of the runner.
//!
//! The runner builds the prompt of a conversation with the chat template of
//! the model. This module is the library's way of reaching that template, so
//! that the binary, the endpoint of the product and the window of the product
//! all build the same prompt from the same messages.
//!
//! There is one template: [`tokenizer::render_chatml`]. Nothing here writes a
//! second one.

/// The prompt of a conversation, with the chat template of the runner.
///
/// The messages are the turns of the conversation, oldest first, as
/// `(role, content)` pairs. The prompt ends with the assistant turn the model
/// continues.
pub fn build_prompt(messages: &[(String, String)]) -> String {
    tokenizer::render_chatml(messages)
}

/// The prompt of a conversation of one user turn.
///
/// It is the shape the runner's own `--chat` flag builds.
pub fn build_user_prompt(content: &str) -> String {
    build_prompt(&[("user".to_string(), content.to_string())])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_carries_every_turn_in_order() {
        let prompt = build_prompt(&[
            ("user".to_string(), "first".to_string()),
            ("assistant".to_string(), "second".to_string()),
            ("user".to_string(), "third".to_string()),
        ]);
        let first = prompt.find("first").expect("the first turn is in the prompt");
        let second = prompt.find("second").expect("the second turn is in the prompt");
        let third = prompt.find("third").expect("the third turn is in the prompt");
        assert!(first < second && second < third, "the turns keep their order");
    }

    #[test]
    fn an_empty_conversation_is_the_assistant_turn_alone() {
        assert_eq!(build_prompt(&[]), "<|im_start|>assistant\n");
    }

    #[test]
    fn the_user_prompt_is_the_one_turn_conversation() {
        assert_eq!(
            build_user_prompt("hi"),
            build_prompt(&[("user".to_string(), "hi".to_string())])
        );
    }
}
