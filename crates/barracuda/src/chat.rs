//! The conversation of a session.
//!
//! A conversation is the history of a session: the messages that were sent
//! and the replies that came back. Every turn is sent as a prompt built from
//! the whole history with the chat template of the runner, so a conversation
//! reads like a conversation and not like a series of unrelated prompts.
//!
//! The module is egui-free on purpose: the state of a conversation and the
//! path from messages to prompt are unit tested without a display, and the
//! window and the endpoint of the product use the same path.
//!
//! There is one template in the workspace: [`qwen_sm89_runner::chat`]. Nothing
//! here writes a second one.

use qwen_sm89_runner::chat::build_prompt;
use trace::CallTimings;

use crate::runtime::StopReason;

/// The role of a message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    /// The instructions of the system.
    System,
    /// A message of the user.
    User,
    /// A reply of the model.
    Assistant,
}

impl Role {
    /// The name of the role, as the chat template writes it.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }

    /// The role of a name, when the name is one the product knows.
    pub fn parse(name: &str) -> Option<Role> {
        match name {
            "system" => Some(Role::System),
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            _ => None,
        }
    }
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Who said it.
    pub role: Role,
    /// What was said.
    pub content: String,
}

impl Message {
    /// A message of a role.
    pub fn new(role: Role, content: impl Into<String>) -> Message {
        Message {
            role,
            content: content.into(),
        }
    }
}

/// The measurements of one reply.
///
/// Every number is `None` when it was not measured. A number that was not
/// measured is never a zero pretending to be one, and never a guess.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Timings {
    /// The tokens of the prompt.
    pub prompt_tokens: Option<u32>,
    /// The tokens the reply holds.
    pub completion_tokens: Option<u32>,
    /// The tokens of the prompt and the reply together.
    pub total_tokens: Option<u32>,
    /// The milliseconds the prefill took.
    pub prefill_ms: Option<f64>,
    /// The rate of the prefill.
    pub prefill_tokens_per_second: Option<f64>,
    /// The milliseconds the decode took.
    pub decode_ms: Option<f64>,
    /// The rate of the decode.
    pub decode_tokens_per_second: Option<f64>,
    /// The milliseconds the whole reply took.
    pub total_ms: Option<f64>,
}

impl Timings {
    /// The timings of a call the product measured itself.
    ///
    /// Every number of a measured call is a measurement, so none of them is
    /// `None` — except the rates, which are `None` when the phase produced
    /// no token at all.
    pub fn measured(timings: &CallTimings) -> Timings {
        Timings {
            prompt_tokens: Some(timings.prompt_tokens),
            completion_tokens: Some(timings.decode_tokens),
            total_tokens: Some(timings.prompt_tokens + timings.decode_tokens),
            prefill_ms: Some(timings.prefill_ms),
            prefill_tokens_per_second: timings.prefill_tokens_per_second,
            decode_ms: Some(timings.decode_ms),
            decode_tokens_per_second: timings.decode_tokens_per_second,
            total_ms: Some(timings.total_ms),
        }
    }
}

/// The conversation of one session.
///
/// The history holds the turns that are finished. The reply that is being
/// produced is held apart, so a half-written reply is never part of the
/// history the next prompt is built from.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Conversation {
    /// The turns that are finished, oldest first.
    messages: Vec<Message>,
    /// The reply that is being produced, when one is.
    reply: Option<Message>,
    /// The measurements of the last reply.
    timings: Option<Timings>,
    /// Why the last reply ended, when the product knows.
    ///
    /// A reply that was cut off by the number of tokens it was allowed looks
    /// like a whole reply, so the reason is kept and the window says so.
    stop: Option<StopReason>,
    /// Why the last turn failed, when it did.
    error: Option<String>,
}

impl Conversation {
    /// A conversation with no turns.
    pub fn new() -> Conversation {
        Conversation::default()
    }

    /// The turns that are finished, oldest first.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// The reply that is being produced, when one is.
    pub fn reply(&self) -> Option<&Message> {
        self.reply.as_ref()
    }

    /// The text of the reply that is being produced.
    pub fn reply_text(&self) -> &str {
        self.reply.as_ref().map(|m| m.content.as_str()).unwrap_or("")
    }

    /// The measurements of the last reply.
    pub fn timings(&self) -> Option<&Timings> {
        self.timings.as_ref()
    }

    /// Why the last reply ended, when the product knows.
    pub fn stop(&self) -> Option<StopReason> {
        self.stop
    }

    /// Whether the last reply was cut off before the model ended it.
    pub fn cut_short(&self) -> bool {
        self.stop == Some(StopReason::Length)
    }

    /// Why the last turn failed, when it did.
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    /// Whether a reply is being produced.
    pub fn streaming(&self) -> bool {
        self.reply.is_some()
    }

    /// Adds the message of the user and returns the prompt of the whole
    /// conversation.
    ///
    /// The prompt is built from the finished turns and the new one, so the
    /// model sees the conversation and not only the last question.
    pub fn push_user(&mut self, content: &str) -> String {
        self.messages.push(Message::new(Role::User, content));
        self.reply = Some(Message::new(Role::Assistant, String::new()));
        self.timings = None;
        self.stop = None;
        self.error = None;
        self.prompt()
    }

    /// The prompt of the conversation, with the chat template of the runner.
    pub fn prompt(&self) -> String {
        prompt_of(&self.messages)
    }

    /// Adds the text a token added to the reply.
    pub fn push_token(&mut self, text: &str) {
        let reply = self
            .reply
            .get_or_insert_with(|| Message::new(Role::Assistant, String::new()));
        reply.content.push_str(text);
    }

    /// The reply is finished: it joins the history and its measurements are
    /// kept.
    ///
    /// `stop` is why the reply ended, when the product knows. A reason it does
    /// not know is `None`: it is never read as one of the reasons it knows.
    pub fn finish(&mut self, timings: Timings, stop: Option<StopReason>) {
        if let Some(reply) = self.reply.take() {
            self.messages.push(reply);
        }
        self.timings = Some(timings);
        self.stop = stop;
    }

    /// Takes back the message of the user that was just added and was not sent.
    ///
    /// A turn that is refused before it runs leaves nothing behind: the message
    /// is not in the history, so sending it again sends it once.
    pub fn retract_user(&mut self) {
        if matches!(self.messages.last(), Some(Message { role: Role::User, .. })) {
            self.messages.pop();
        }
        self.reply = None;
        self.stop = None;
    }

    /// The turn failed: the reason is kept and the half-written reply stays
    /// out of the history.
    pub fn fail(&mut self, reason: &str) {
        self.reply = None;
        self.stop = None;
        self.error = Some(reason.to_string());
    }

    /// Starts a new conversation. The session is not touched: only the
    /// history of the conversation is dropped.
    pub fn clear(&mut self) {
        self.messages.clear();
        self.reply = None;
        self.timings = None;
        self.stop = None;
        self.error = None;
    }
}

/// The prompt of a conversation, with the chat template of the runner.
///
/// This is the one path from messages to prompt: the endpoint of the product
/// and the window of the product both build their prompt with it.
pub fn prompt_of(messages: &[Message]) -> String {
    let turns: Vec<(String, String)> = messages
        .iter()
        .map(|message| (message.role.as_str().to_string(), message.content.clone()))
        .collect();
    build_prompt(&turns)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A conversation of two turns, the first one finished.
    fn two_turns() -> Conversation {
        let mut conversation = Conversation::new();
        conversation.push_user("the first question");
        conversation.push_token("the first answer");
        conversation.finish(Timings::default(), Some(StopReason::EndOfText));
        conversation
    }

    #[test]
    fn a_reply_that_was_cut_short_says_so() {
        let mut conversation = Conversation::new();
        conversation.push_user("a question");
        conversation.push_token("half an answer");
        conversation.finish(Timings::default(), Some(StopReason::Length));
        assert_eq!(conversation.stop(), Some(StopReason::Length));
        assert!(conversation.cut_short());
    }

    #[test]
    fn a_reply_the_model_ended_is_not_cut_short() {
        let conversation = two_turns();
        assert_eq!(conversation.stop(), Some(StopReason::EndOfText));
        assert!(!conversation.cut_short());
    }

    #[test]
    fn a_reason_the_product_does_not_know_is_not_one_it_knows() {
        let mut conversation = Conversation::new();
        conversation.push_user("a question");
        conversation.push_token("an answer");
        conversation.finish(Timings::default(), None);
        assert_eq!(conversation.stop(), None);
        assert!(!conversation.cut_short());
    }

    #[test]
    fn a_new_turn_drops_the_reason_of_the_turn_before_it() {
        let mut conversation = Conversation::new();
        conversation.push_user("a question");
        conversation.push_token("half an answer");
        conversation.finish(Timings::default(), Some(StopReason::Length));
        conversation.push_user("another question");
        assert_eq!(conversation.stop(), None);
        assert!(!conversation.cut_short());
    }

    #[test]
    fn a_failed_turn_drops_the_reason_of_the_turn_before_it() {
        let mut conversation = Conversation::new();
        conversation.push_user("a question");
        conversation.push_token("half an answer");
        conversation.finish(Timings::default(), Some(StopReason::Length));
        conversation.push_user("another question");
        conversation.fail("the session is busy");
        assert_eq!(conversation.stop(), None);
        assert!(!conversation.cut_short());
    }

    #[test]
    fn a_two_turn_history_produces_a_prompt_with_both_turns_in_order() {
        let mut conversation = two_turns();
        conversation.push_user("the second question");        let prompt = conversation.prompt();

        let first = prompt
            .find("the first question")
            .expect("the first turn is in the prompt");
        let answer = prompt
            .find("the first answer")
            .expect("the first reply is in the prompt");
        let second = prompt
            .find("the second question")
            .expect("the second turn is in the prompt");
        assert!(first < answer, "the question comes before its reply");
        assert!(answer < second, "the turns keep their order");
    }

    #[test]
    fn an_empty_history_is_handled() {
        let conversation = Conversation::new();
        assert!(conversation.messages().is_empty());
        let prompt = conversation.prompt();
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
        assert!(!prompt.contains("user"));
    }

    #[test]
    fn clearing_resets_the_conversation() {
        let mut conversation = two_turns();
        conversation.clear();
        assert!(conversation.messages().is_empty());
        assert!(conversation.reply().is_none());
        assert!(conversation.timings().is_none());
        assert!(conversation.error().is_none());
        assert!(!conversation.streaming());
    }

    #[test]
    fn a_reply_that_is_being_produced_is_not_part_of_the_history_yet() {
        let mut conversation = Conversation::new();
        conversation.push_user("a question");
        conversation.push_token("half an answer");
        assert!(conversation.streaming());
        assert_eq!(conversation.messages().len(), 1);
        assert_eq!(conversation.reply_text(), "half an answer");
        assert!(!conversation.prompt().contains("half an answer"));
    }

    #[test]
    fn a_finished_reply_joins_the_history() {
        let conversation = two_turns();
        assert_eq!(conversation.messages().len(), 2);
        assert_eq!(conversation.messages()[1].role, Role::Assistant);
        assert_eq!(conversation.messages()[1].content, "the first answer");
        assert!(!conversation.streaming());
    }

    #[test]
    fn a_turn_that_was_refused_leaves_nothing_in_the_history() {
        let mut conversation = Conversation::new();
        conversation.push_user("a question");
        conversation.retract_user();
        conversation.fail("the session is busy");
        assert!(conversation.messages().is_empty());
        assert_eq!(conversation.error(), Some("the session is busy"));
        assert!(!conversation.streaming());
    }

    #[test]
    fn taking_a_message_back_never_takes_a_reply_with_it() {
        let mut conversation = two_turns();
        conversation.retract_user();
        assert_eq!(conversation.messages().len(), 2);
        assert_eq!(conversation.messages()[1].role, Role::Assistant);
    }

    #[test]
    fn a_failed_turn_keeps_its_reason_and_leaves_the_history_alone() {
        let mut conversation = Conversation::new();
        conversation.push_user("a question");
        conversation.fail("the session is busy");
        assert_eq!(conversation.error(), Some("the session is busy"));
        assert_eq!(conversation.messages().len(), 1);
        assert!(!conversation.streaming());
    }

    #[test]
    fn the_prompt_of_a_conversation_is_the_prompt_of_its_messages() {
        let conversation = two_turns();
        assert_eq!(conversation.prompt(), prompt_of(conversation.messages()));
    }

    #[test]
    fn the_measured_timings_carry_every_number_of_the_call() {
        let timings = Timings::measured(&CallTimings {
            prompt_tokens: 12,
            prefill_ms: 3.5,
            prefill_tokens_per_second: Some(3428.0),
            decode_tokens: 4,
            decode_ms: 2.0,
            decode_tokens_per_second: Some(2000.0),
            total_ms: 5.5,
        });
        assert_eq!(timings.prompt_tokens, Some(12));
        assert_eq!(timings.completion_tokens, Some(4));
        assert_eq!(timings.total_tokens, Some(16));
        assert_eq!(timings.prefill_ms, Some(3.5));
        assert_eq!(timings.decode_tokens_per_second, Some(2000.0));
    }

    #[test]
    fn a_role_the_product_does_not_know_is_refused() {
        assert_eq!(Role::parse("user"), Some(Role::User));
        assert_eq!(Role::parse("tool"), None);
    }
}
