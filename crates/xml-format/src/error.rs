//! Errors of the format layer.
use std::fmt;

/// A malformed document, with the byte offset the problem was found at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XmlError {
    pub offset: usize,
    pub message: String,
}

impl XmlError {
    pub fn new(offset: usize, message: impl Into<String>) -> Self {
        XmlError { offset, message: message.into() }
    }
}

impl fmt::Display for XmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.message, self.offset)
    }
}

impl std::error::Error for XmlError {}

pub type XmlResult<T> = Result<T, XmlError>;
