// altoba - interpreter for the ALTOBA scripting language
//
// Syntax overview:
//   print <expr>
//   set <ident> as <expr>
//   set <ident> as <expr> then set <ident> as <expr>   -- 'then' separates statements
//   if <cond>, do:
//       <indented block>
//   if not:
//       <indented block>
//   for <ident> in <expr>, do:
//       <indented block>
//
// Type conversions:  int of <expr>  |  dec of <expr>  |  string of <expr>  |  bool of <expr>
// Unicode chars:     char of U+XXXX
// List indexing:     index <n> of <list>
//
// Statements must be separated by 'then' or a newline — commas between
// statements are not allowed.  Commas inside 'if'/'for' headers are
// part of that syntax and remain valid.
//
// Numbers are arbitrary-precision decimals (bigdecimal crate): 0.1 + 0.2
// is exactly 0.3.
//
// Usage:
//   cargo build --release
//   ./target/release/altoba script.alt   # run a .alt file
//   ./target/release/altoba              # run the built-in demo

use bigdecimal::BigDecimal;
use std::collections::HashMap;
use std::env;
use std::fmt;
use std::fs;
use std::process;
use std::str::FromStr;

// ---------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Print,
    Set,
    As,
    Then,
    If,
    Do,
    Not,
    For,
    In,
    Index,
    CharKw, // the keyword 'char', distinct from Token::Char(char) values
    StringKw,
    IntKw,
    DecKw,
    BoolKw,
    Of,
    Colon,
    Ident(String),
    Number(String), // raw digit text; parsed to BigDecimal by the parser
    Str(String),
    Char(char),
    Plus,
    Minus,
    Star,
    Slash,
    Gt,
    Lt,
    Ge,
    Le,
    EqEq,
    NotEq,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Dot,
    Comma,
    Newline,
    Eof,
}

// Each token carries its source line and the indentation (leading
// whitespace width) of the line it appears on, so the parser can turn
// indentation into block structure for `if`/`for` statements.
type Tok = (Token, usize, usize);

struct Lexer {
    chars: Vec<char>,
    pos: usize,
    line: usize,
}

impl Lexer {
    fn new(src: &str) -> Self {
        Lexer {
            chars: src.chars().collect(),
            pos: 0,
            line: 1,
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<char> {
        self.chars.get(self.pos + offset).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let c = self.peek();
        if c == Some('\n') {
            self.line += 1;
        }
        self.pos += 1;
        c
    }

    fn tokenize(mut self) -> Result<Vec<Tok>, String> {
        let mut tokens: Vec<Tok> = Vec::new();
        let mut at_line_start = true;
        let mut indent = 0usize;

        loop {
            if at_line_start {
                let mut w = 0usize;
                while matches!(self.peek(), Some(' ') | Some('\t')) {
                    w += 1;
                    self.advance();
                }
                indent = w;
                at_line_start = false;
            } else {
                while matches!(self.peek(), Some(' ') | Some('\t') | Some('\r')) {
                    self.advance();
                }
            }

            // skip comments starting with #
            if self.peek() == Some('#') {
                while self.peek().is_some() && self.peek() != Some('\n') {
                    self.advance();
                }
            }

            let line = self.line;
            let c = match self.peek() {
                None => {
                    tokens.push((Token::Eof, line, indent));
                    break;
                }
                Some(c) => c,
            };

            match c {
                '\n' => {
                    self.advance();
                    tokens.push((Token::Newline, line, indent));
                    at_line_start = true;
                }
                ',' => {
                    self.advance();
                    tokens.push((Token::Comma, line, indent));
                }
                ':' => {
                    self.advance();
                    tokens.push((Token::Colon, line, indent));
                }
                '+' => {
                    self.advance();
                    tokens.push((Token::Plus, line, indent));
                }
                '-' => {
                    self.advance();
                    tokens.push((Token::Minus, line, indent));
                }
                '*' => {
                    self.advance();
                    tokens.push((Token::Star, line, indent));
                }
                '/' => {
                    self.advance();
                    tokens.push((Token::Slash, line, indent));
                }
                '(' => {
                    self.advance();
                    tokens.push((Token::LParen, line, indent));
                }
                ')' => {
                    self.advance();
                    tokens.push((Token::RParen, line, indent));
                }
                '[' => {
                    self.advance();
                    tokens.push((Token::LBracket, line, indent));
                }
                ']' => {
                    self.advance();
                    tokens.push((Token::RBracket, line, indent));
                }
                '.' => {
                    self.advance();
                    tokens.push((Token::Dot, line, indent));
                }
                '>' => {
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        tokens.push((Token::Ge, line, indent));
                    } else {
                        tokens.push((Token::Gt, line, indent));
                    }
                }
                '<' => {
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        tokens.push((Token::Le, line, indent));
                    } else {
                        tokens.push((Token::Lt, line, indent));
                    }
                }
                '=' => {
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        tokens.push((Token::EqEq, line, indent));
                    } else {
                        return Err(format!("lex error on line {}: unexpected '=' — did you mean '=='?", line));
                    }
                }
                '!' => {
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        tokens.push((Token::NotEq, line, indent));
                    } else {
                        return Err(format!("lex error on line {}: unexpected '!' — did you mean '!='?", line));
                    }
                }
                // single-quoted character literals  'x'
                '\'' => {
                    self.advance(); // consume opening quote
                    let ch = match self.peek() {
                        None => return Err(format!("lex error on line {}: unterminated character literal — missing closing \"'\"", line)),
                        Some('\'') => return Err(format!("lex error on line {}: empty character literal — write a character between the quotes, e.g. 'A'", line)),
                        Some(c) => { self.advance(); c }
                    };
                    match self.peek() {
                        Some('\'') => { self.advance(); }
                        _ => return Err(format!("lex error on line {}: character literal must contain exactly one character — use a string for multiple characters", line)),
                    }
                    tokens.push((Token::Char(ch), line, indent));
                }
                // straight quote or curly quotes for strings
                '"' | '\u{201C}' | '\u{201D}' => {
                    let closing: &[char] = if c == '"' {
                        &['"']
                    } else {
                        &['\u{201C}', '\u{201D}']
                    };
                    self.advance(); // consume opening quote
                    let mut s = String::new();
                    loop {
                        match self.peek() {
                            None => return Err(format!("lex error on line {}: unterminated string — missing closing '\"'", line)),
                            Some(ch) if closing.contains(&ch) => {
                                self.advance();
                                break;
                            }
                            Some(ch) => {
                                s.push(ch);
                                self.advance();
                            }
                        }
                    }
                    tokens.push((Token::Str(s), line, indent));
                }
                _ if c.is_ascii_digit() => {
                    let mut s = String::new();
                    while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                        s.push(self.advance().unwrap());
                    }
                    if self.peek() == Some('.') && matches!(self.peek_at(1), Some(ch) if ch.is_ascii_digit())
                    {
                        s.push(self.advance().unwrap()); // '.'
                        while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
                            s.push(self.advance().unwrap());
                        }
                    }
                    tokens.push((Token::Number(s), line, indent));
                }
                _ if c.is_alphabetic() || c == '_' => {
                    let mut s = String::new();
                    while matches!(self.peek(), Some(ch) if ch.is_alphanumeric() || ch == '_') {
                        s.push(self.advance().unwrap());
                    }
                    // U+XXXX unicode codepoint literal → Char token
                    if s == "U"
                        && self.peek() == Some('+')
                        && matches!(self.peek_at(1), Some(c) if c.is_ascii_hexdigit())
                    {
                        self.advance(); // consume '+'
                        let mut hex = String::new();
                        while matches!(self.peek(), Some(c) if c.is_ascii_hexdigit()) {
                            hex.push(self.advance().unwrap());
                        }
                        let codepoint = u32::from_str_radix(&hex, 16)
                            .map_err(|_| format!("lex error on line {}: invalid Unicode codepoint U+{} — expected hex digits after 'U+'", line, hex))?;
                        let ch = char::from_u32(codepoint)
                            .ok_or_else(|| format!("lex error on line {}: U+{} is not a valid Unicode scalar value", line, hex))?;
                        tokens.push((Token::Char(ch), line, indent));
                        continue;
                    }

                    let tok = match s.as_str() {
                        "print" => Token::Print,
                        "set" => Token::Set,
                        "as" => Token::As,
                        "then" => Token::Then,
                        "if" => Token::If,
                        "do" => Token::Do,
                        "not" => Token::Not,
                        "for" => Token::For,
                        "in" => Token::In,
                        "index" => Token::Index,
                        "char" => Token::CharKw,
                        "string" => Token::StringKw,
                        "int" => Token::IntKw,
                        "dec" => Token::DecKw,
                        "bool" => Token::BoolKw,
                        "of" => Token::Of,
                        _ => Token::Ident(s),
                    };
                    tokens.push((tok, line, indent));
                }
                other => {
                    return Err(format!("lex error on line {}: unexpected character '{}' — this character is not part of the ALTOBA language", line, other));
                }
            }
        }

        Ok(tokens)
    }
}

// ---------------------------------------------------------------------
// AST
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Expr {
    Num(BigDecimal),
    Str(String),
    Char(char),
    Var(String),
    Neg(Box<Expr>),
    BinOp(Box<Expr>, BinOpKind, Box<Expr>),
    ListLit(Vec<Expr>),
    Cast(CastKind, Box<Expr>),
    Index(Box<Expr>, Box<Expr>), // (index_expr, list_expr)
}

#[derive(Debug, Clone, Copy)]
enum CastKind {
    ToString,
    ToInt,
    ToDec,
    ToBool,
}

#[derive(Debug, Clone, Copy)]
enum BinOpKind {
    Add,
    Sub,
    Mul,
    Div,
    Gt,
    Lt,
    Ge,
    Le,
    Eq,
    Ne,
}

#[derive(Debug, Clone)]
enum Stmt {
    Print(Expr),
    Set(String, Expr),
    If(Expr, Vec<Stmt>, Option<Vec<Stmt>>),
    For(String, Expr, Vec<Stmt>),
}

// ---------------------------------------------------------------------
// Parser helpers
// ---------------------------------------------------------------------

/// Returns a human-readable name for a token, used in error messages.
fn token_display(tok: &Token) -> String {
    match tok {
        Token::Print    => "'print'".into(),
        Token::Set      => "'set'".into(),
        Token::As       => "'as'".into(),
        Token::Then     => "'then'".into(),
        Token::If       => "'if'".into(),
        Token::Do       => "'do'".into(),
        Token::Not      => "'not'".into(),
        Token::For      => "'for'".into(),
        Token::In       => "'in'".into(),
        Token::Index    => "'index'".into(),
        Token::CharKw   => "'char'".into(),
        Token::StringKw => "'string'".into(),
        Token::IntKw    => "'int'".into(),
        Token::DecKw    => "'dec'".into(),
        Token::BoolKw   => "'bool'".into(),
        Token::Of       => "'of'".into(),
        Token::Colon    => "':'".into(),
        Token::Ident(s) => format!("identifier '{}'", s),
        Token::Number(s)=> format!("number '{}'", s),
        Token::Str(s)   => format!("string \"{}\"", s),
        Token::Char(c)  => format!("character literal '{}'", c),
        Token::Plus     => "'+'".into(),
        Token::Minus    => "'-'".into(),
        Token::Star     => "'*'".into(),
        Token::Slash    => "'/'".into(),
        Token::Gt       => "'>'".into(),
        Token::Lt       => "'<'".into(),
        Token::Ge       => "'>='".into(),
        Token::Le       => "'<='".into(),
        Token::EqEq     => "'=='".into(),
        Token::NotEq    => "'!='".into(),
        Token::LParen   => "'('".into(),
        Token::RParen   => "')'".into(),
        Token::LBracket => "'['".into(),
        Token::RBracket => "']'".into(),
        Token::Dot      => "'.'".into(),
        Token::Comma    => "','".into(),
        Token::Newline  => "end of line".into(),
        Token::Eof      => "end of file".into(),
    }
}

/// Returns the type name of a value, used in runtime error messages.
fn value_type_name(v: &Value) -> &'static str {
    match v {
        Value::Number(_) => "number",
        Value::Str(_)    => "string",
        Value::Char(_)   => "char",
        Value::Bool(_)   => "bool",
        Value::List(_)   => "list",
    }
}

// ---------------------------------------------------------------------
// Parser (recursive descent)
// ---------------------------------------------------------------------

struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn new(tokens: Vec<Tok>) -> Self {
        Parser { tokens, pos: 0 }
    }

    fn peek(&self) -> &Token {
        &self.tokens[self.pos].0
    }

    fn line(&self) -> usize {
        self.tokens[self.pos].1
    }

    fn indent(&self) -> usize {
        self.tokens[self.pos].2
    }

    fn advance(&mut self) -> Token {
        let t = self.tokens[self.pos].0.clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn expect(&mut self, tok: &Token) -> Result<(), String> {
        if self.peek() == tok {
            self.advance();
            Ok(())
        } else {
            Err(format!(
                "parse error on line {}: expected {}, found {}",
                self.line(),
                token_display(tok),
                token_display(self.peek())
            ))
        }
    }

    // Skips statement separators: newlines and 'then'.
    // Commas are NOT valid statement separators — use 'then' instead.
    fn skip_separators(&mut self) {
        while matches!(self.peek(), Token::Newline | Token::Then) {
            self.advance();
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        self.skip_separators();
        while *self.peek() != Token::Eof {
            let stmt = self.parse_statement()?;
            let is_block_stmt = matches!(stmt, Stmt::If(..) | Stmt::For(..));
            stmts.push(stmt);
            // After a statement, the next thing must be 'then', a newline,
            // or EOF.  A comma here means the programmer used the old
            // comma-separator style — give a clear error.
            if !is_block_stmt {
                if matches!(self.peek(), Token::Comma) {
                    return Err(format!(
                        "parse error on line {}: statements must be separated by 'then', not ','  \
                         (e.g. 'set a as 1 then set b as 2')",
                        self.line()
                    ));
                }
                if !matches!(self.peek(), Token::Newline | Token::Then | Token::Eof) {
                    return Err(format!(
                        "parse error on line {}: expected 'then' or a new line after statement, found {}",
                        self.line(),
                        token_display(self.peek())
                    ));
                }
            }
            self.skip_separators();
        }
        Ok(stmts)
    }

    // Parses an indented block: every statement whose line indent is
    // strictly greater than `base_indent` belongs to the block. Stops at
    // the first line with indent <= base_indent, or EOF.
    fn parse_block(&mut self, base_indent: usize) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        loop {
            self.skip_separators();
            if *self.peek() == Token::Eof {
                break;
            }
            if self.indent() <= base_indent {
                break;
            }
            let stmt = self.parse_statement()?;
            let is_block_stmt = matches!(stmt, Stmt::If(..) | Stmt::For(..));
            stmts.push(stmt);
            if !is_block_stmt {
                if matches!(self.peek(), Token::Comma) {
                    return Err(format!(
                        "parse error on line {}: statements must be separated by 'then', not ','",
                        self.line()
                    ));
                }
                if !matches!(self.peek(), Token::Newline | Token::Then | Token::Eof) {
                    return Err(format!(
                        "parse error on line {}: expected 'then' or a new line after statement, found {}",
                        self.line(),
                        token_display(self.peek())
                    ));
                }
            }
        }
        if stmts.is_empty() {
            return Err(format!(
                "parse error on line {}: expected an indented block of statements here",
                self.line()
            ));
        }
        Ok(stmts)
    }

    fn parse_statement(&mut self) -> Result<Stmt, String> {
        match self.peek().clone() {
            Token::Print => {
                self.advance();
                let expr = self.parse_expr()?;
                Ok(Stmt::Print(expr))
            }
            Token::Set => {
                self.advance();
                let name = match self.advance() {
                    Token::Ident(n) => n,
                    other => {
                        return Err(format!(
                            "parse error on line {}: expected a variable name after 'set', found {}",
                            self.line(),
                            token_display(&other)
                        ))
                    }
                };
                self.expect(&Token::As)?;
                let expr = self.parse_expr()?;
                Ok(Stmt::Set(name, expr))
            }
            Token::If => {
                let if_indent = self.indent();
                self.advance(); // consume 'if'

                // "if not:" is only valid as the else-arm of a preceding
                // if, and is consumed from inside that arm below - it
                // should never be encountered as a fresh statement.
                if *self.peek() == Token::Not {
                    return Err(format!(
                        "parse error on line {}: 'if not:' must follow an 'if ..., do:' block — it cannot appear on its own",
                        self.line()
                    ));
                }

                let cond = self.parse_expr()?;
                self.expect(&Token::Comma)?;
                self.expect(&Token::Do)?;
                self.expect(&Token::Colon)?;
                self.skip_separators();
                let then_block = self.parse_block(if_indent)?;

                // Look for a matching "if not:" at the same indent level.
                let mut else_block = None;
                if *self.peek() == Token::If && self.indent() == if_indent {
                    let save = self.pos;
                    self.advance(); // tentatively consume 'if'
                    if *self.peek() == Token::Not {
                        self.advance(); // consume 'not'
                        self.expect(&Token::Colon)?;
                        self.skip_separators();
                        else_block = Some(self.parse_block(if_indent)?);
                    } else {
                        self.pos = save; // not an else-arm; restore
                    }
                }

                Ok(Stmt::If(cond, then_block, else_block))
            }
            Token::For => {
                let for_indent = self.indent();
                self.advance(); // consume 'for'
                let name = match self.advance() {
                    Token::Ident(n) => n,
                    other => {
                        return Err(format!(
                            "parse error on line {}: expected a variable name after 'for', found {}",
                            self.line(),
                            token_display(&other)
                        ))
                    }
                };
                self.expect(&Token::In)?;
                let iter_expr = self.parse_expr()?;
                self.expect(&Token::Comma)?;
                self.expect(&Token::Do)?;
                self.expect(&Token::Colon)?;
                self.skip_separators();
                let body = self.parse_block(for_indent)?;
                Ok(Stmt::For(name, iter_expr, body))
            }
            other => Err(format!(
                "parse error on line {}: expected a statement ('set', 'print', 'if', 'for'), found {}",
                self.line(),
                token_display(&other)
            )),
        }
    }

    // expr := comparison
    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_comparison()
    }

    // comparison := arith ((> | < | >= | <= | == | !=) arith)?
    fn parse_comparison(&mut self) -> Result<Expr, String> {
        let node = self.parse_arith()?;
        let op = match self.peek() {
            Token::Gt => BinOpKind::Gt,
            Token::Lt => BinOpKind::Lt,
            Token::Ge => BinOpKind::Ge,
            Token::Le => BinOpKind::Le,
            Token::EqEq => BinOpKind::Eq,
            Token::NotEq => BinOpKind::Ne,
            _ => return Ok(node),
        };
        self.advance();
        let rhs = self.parse_arith()?;
        Ok(Expr::BinOp(Box::new(node), op, Box::new(rhs)))
    }

    // arith := term (('+' | '-') term)*
    fn parse_arith(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_term()?;
        loop {
            let op = match self.peek() {
                Token::Plus => BinOpKind::Add,
                Token::Minus => BinOpKind::Sub,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_term()?;
            node = Expr::BinOp(Box::new(node), op, Box::new(rhs));
        }
        Ok(node)
    }

    // term := factor (('*' | '/') factor)*
    fn parse_term(&mut self) -> Result<Expr, String> {
        let mut node = self.parse_factor()?;
        loop {
            let op = match self.peek() {
                Token::Star => BinOpKind::Mul,
                Token::Slash => BinOpKind::Div,
                _ => break,
            };
            self.advance();
            let rhs = self.parse_factor()?;
            node = Expr::BinOp(Box::new(node), op, Box::new(rhs));
        }
        Ok(node)
    }

    // factor := NUMBER | STRING | IDENT | '(' expr ')' | '[' list ']' | '-' factor
    fn parse_factor(&mut self) -> Result<Expr, String> {
        match self.advance() {
            Token::Number(s) => {
                let n = BigDecimal::from_str(&s)
                    .map_err(|e| format!("parse error on line {}: invalid number '{}' — {}", self.line(), s, e))?;
                Ok(Expr::Num(n))
            }
            Token::Str(s) => Ok(Expr::Str(s)),
            Token::Char(c) => Ok(Expr::Char(c)),
            Token::Index => {
                // index <expr> of <list_expr>
                let idx_expr = self.parse_expr()?;
                match self.advance() {
                    Token::Of => {}
                    other => return Err(format!(
                        "parse error on line {}: expected 'of' after index expression, found {} — syntax is 'index <n> of <list>'",
                        self.line(), token_display(&other)
                    )),
                }
                let list_expr = self.parse_expr()?;
                Ok(Expr::Index(Box::new(idx_expr), Box::new(list_expr)))
            }
            Token::CharKw => {
                // char of U+XXXX — the lexer already decoded U+XXXX into a Char token
                match self.advance() {
                    Token::Of => {}
                    other => return Err(format!(
                        "parse error on line {}: expected 'of' after 'char', found {} — syntax is 'char of U+XXXX'",
                        self.line(), token_display(&other)
                    )),
                }
                match self.advance() {
                    Token::Char(c) => Ok(Expr::Char(c)),
                    other => Err(format!(
                        "parse error on line {}: expected a Unicode codepoint (e.g. U+1F600) after 'char of', found {}",
                        self.line(), token_display(&other)
                    )),
                }
            }
            tok @ Token::StringKw
            | tok @ Token::IntKw
            | tok @ Token::DecKw
            | tok @ Token::BoolKw => {
                let (kind, kw) = match tok {
                    Token::StringKw => (CastKind::ToString, "string"),
                    Token::IntKw    => (CastKind::ToInt,    "int"),
                    Token::DecKw    => (CastKind::ToDec,    "dec"),
                    Token::BoolKw   => (CastKind::ToBool,   "bool"),
                    _ => unreachable!(),
                };
                match self.advance() {
                    Token::Of => {}
                    other => return Err(format!(
                        "parse error on line {}: expected 'of' after '{}', found {} — syntax is '{} of <expr>'",
                        self.line(), kw, token_display(&other), kw
                    )),
                }
                let expr = self.parse_expr()?;
                Ok(Expr::Cast(kind, Box::new(expr)))
            }
            Token::Ident(name) => Ok(Expr::Var(name)),
            Token::Minus => Ok(Expr::Neg(Box::new(self.parse_factor()?))),
            Token::LParen => {
                let e = self.parse_expr()?;
                self.expect(&Token::RParen)?;
                Ok(e)
            }
            Token::LBracket => {
                let mut elems = Vec::new();
                if *self.peek() != Token::RBracket {
                    loop {
                        elems.push(self.parse_expr()?);
                        if *self.peek() == Token::Comma {
                            self.advance();
                            if *self.peek() == Token::RBracket {
                                break; // allow trailing comma
                            }
                        } else {
                            break;
                        }
                    }
                }
                self.expect(&Token::RBracket)?;
                Ok(Expr::ListLit(elems))
            }
            other => Err(format!(
                "parse error on line {}: unexpected {} — expected a value, variable, or expression",
                self.line(),
                token_display(&other)
            )),
        }
    }
}

// ---------------------------------------------------------------------
// Interpreter
// ---------------------------------------------------------------------

#[derive(Debug, Clone)]
enum Value {
    Number(BigDecimal),
    Str(String),
    Char(char),
    Bool(bool),
    List(Vec<Value>),
}

impl Value {
    fn truthy(&self) -> bool {
        match self {
            Value::Number(n) => n != &BigDecimal::from(0),
            Value::Str(s) => !s.is_empty(),
            Value::Char(_) => true,
            Value::Bool(b) => *b,
            Value::List(items) => !items.is_empty(),
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            // BigDecimal's normalized() trims trailing zeros exactly (no
            // floating-point rounding), and to_plain_string() avoids
            // switching to scientific notation for large round numbers.
            Value::Number(n) => write!(f, "{}", n.normalized().to_plain_string()),
            Value::Str(s) => write!(f, "{}", s),
            Value::Char(c) => write!(f, "{}", c),
            Value::Bool(b) => write!(f, "{}", b),
            Value::List(items) => {
                write!(f, "[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", item)?;
                }
                write!(f, "]")
            }
        }
    }
}

struct Interpreter {
    vars: HashMap<String, Value>,
}

impl Interpreter {
    fn new() -> Self {
        Interpreter {
            vars: HashMap::new(),
        }
    }

    fn run(&mut self, program: &[Stmt]) -> Result<(), String> {
        for stmt in program {
            self.exec(stmt)?;
        }
        Ok(())
    }

    fn exec(&mut self, stmt: &Stmt) -> Result<(), String> {
        match stmt {
            Stmt::Print(expr) => {
                let v = self.eval(expr)?;
                println!("{}", v);
                Ok(())
            }
            Stmt::Set(name, expr) => {
                let v = self.eval(expr)?;
                self.vars.insert(name.clone(), v);
                Ok(())
            }
            Stmt::If(cond, then_block, else_block) => {
                let c = self.eval(cond)?;
                if c.truthy() {
                    self.run(then_block)?;
                } else if let Some(else_stmts) = else_block {
                    self.run(else_stmts)?;
                }
                Ok(())
            }
            Stmt::For(var, iter_expr, body) => {
                let iterable = self.eval(iter_expr)?;
                let items = match iterable {
                    Value::List(items) => items,
                    other => {
                        return Err(format!(
                            "runtime error: 'for' can only iterate over a list, but got a {} value",
                            value_type_name(&other)
                        ))
                    }
                };
                for item in items {
                    self.vars.insert(var.clone(), item);
                    self.run(body)?;
                }
                Ok(())
            }
        }
    }

    fn eval(&self, expr: &Expr) -> Result<Value, String> {
        match expr {
            Expr::Num(n) => Ok(Value::Number(n.clone())),
            Expr::Str(s) => Ok(Value::Str(s.clone())),
            Expr::Char(c) => Ok(Value::Char(*c)),
            Expr::Var(name) => self
                .vars
                .get(name)
                .cloned()
                .ok_or_else(|| format!("runtime error: '{}' is not defined — did you forget to 'set {} as ...'?", name, name)),
            Expr::Neg(inner) => match self.eval(inner)? {
                Value::Number(n) => Ok(Value::Number(-n)),
                other => Err(format!("runtime error: cannot negate a {} value", value_type_name(&other))),
            },
            Expr::BinOp(lhs, op, rhs) => {
                let l = self.eval(lhs)?;
                let r = self.eval(rhs)?;
                self.apply_op(l, *op, r)
            }
            Expr::ListLit(elems) => {
                let mut items = Vec::with_capacity(elems.len());
                for e in elems {
                    items.push(self.eval(e)?);
                }
                Ok(Value::List(items))
            }
            Expr::Index(idx_expr, list_expr) => {
                let idx = self.eval(idx_expr)?;
                let list = self.eval(list_expr)?;
                let items = match list {
                    Value::List(items) => items,
                    other => return Err(format!(
                        "runtime error: 'index of' requires a list, but got a {} value",
                        value_type_name(&other)
                    )),
                };
                let i = match idx {
                    Value::Number(n) => {
                        let s = n.round(0).to_plain_string();
                        s.parse::<i64>().map_err(|_| format!("runtime error: index '{}' is not a valid integer", s))?
                    }
                    other => return Err(format!(
                        "runtime error: list index must be a number, got a {} value",
                        value_type_name(&other)
                    )),
                };
                let len = items.len() as i64;
                // support negative indexing: -1 is the last element
                let actual = if i < 0 { len + i } else { i };
                if actual < 0 || actual >= len {
                    return Err(format!(
                        "runtime error: index {} is out of range — list has {} element{}",
                        i, len, if len == 1 { "" } else { "s" }
                    ));
                }
                Ok(items[actual as usize].clone())
            }
            Expr::Cast(kind, inner) => {
                let v = self.eval(inner)?;
                match kind {
                    CastKind::ToString => Ok(Value::Str(v.to_string())),
                    CastKind::ToBool  => match v {
                        Value::Str(s) => match s.trim().to_lowercase().as_str() {
                            "true"  => Ok(Value::Bool(true)),
                            "false" => Ok(Value::Bool(false)),
                            // fall back to truthiness for any other string
                            _ => Ok(Value::Bool(!s.is_empty())),
                        },
                        other => Ok(Value::Bool(other.truthy())),
                    },
                    CastKind::ToInt => match v {
                        Value::Number(n) => Ok(Value::Number(n.round(0))),
                        Value::Str(s) => {
                            let n = BigDecimal::from_str(s.trim())
                                .map_err(|_| format!("runtime error: cannot convert string \"{}\" to int — it is not a valid number", s))?;
                            Ok(Value::Number(n.round(0)))
                        }
                        Value::Bool(b) => Ok(Value::Number(if b { BigDecimal::from(1) } else { BigDecimal::from(0) })),
                        Value::Char(c) => Ok(Value::Number(BigDecimal::from(c as u32))),
                        Value::List(_) => Err("runtime error: cannot convert a list to int".to_string()),
                    },
                    CastKind::ToDec => match v {
                        Value::Number(n) => Ok(Value::Number(n)),
                        Value::Str(s) => {
                            let n = BigDecimal::from_str(s.trim())
                                .map_err(|_| format!("runtime error: cannot convert string \"{}\" to dec — it is not a valid number", s))?;
                            Ok(Value::Number(n))
                        }
                        Value::Bool(b) => Ok(Value::Number(if b { BigDecimal::from(1) } else { BigDecimal::from(0) })),
                        Value::Char(c) => Ok(Value::Number(BigDecimal::from(c as u32))),
                        Value::List(_) => Err("runtime error: cannot convert a list to dec".to_string()),
                    },
                }
            }
        }
    }

    fn apply_op(&self, l: Value, op: BinOpKind, r: Value) -> Result<Value, String> {
        use BinOpKind::*;
        match (l, op, r) {
            (Value::Number(a), Add, Value::Number(b)) => Ok(Value::Number(a + b)),
            (Value::Number(a), Sub, Value::Number(b)) => Ok(Value::Number(a - b)),
            (Value::Number(a), Mul, Value::Number(b)) => Ok(Value::Number(a * b)),
            (Value::Number(a), Div, Value::Number(b)) => {
                if b == BigDecimal::from(0) {
                    Err("runtime error: division by zero".to_string())
                } else {
                    // Exact division isn't always representable in a
                    // finite number of decimal digits (e.g. 1/3), so cap
                    // the precision at 50 significant fractional digits,
                    // same spirit as BigDecimal.divide(..., MathContext).
                    Ok(Value::Number((a / b).with_prec(50)))
                }
            }
            (Value::Number(a), Gt, Value::Number(b)) => Ok(Value::Bool(a > b)),
            (Value::Number(a), Lt, Value::Number(b)) => Ok(Value::Bool(a < b)),
            (Value::Number(a), Ge, Value::Number(b)) => Ok(Value::Bool(a >= b)),
            (Value::Number(a), Le, Value::Number(b)) => Ok(Value::Bool(a <= b)),
            (Value::Number(a), Eq, Value::Number(b)) => Ok(Value::Bool(a == b)),
            (Value::Number(a), Ne, Value::Number(b)) => Ok(Value::Bool(a != b)),

            (Value::Str(a), Eq, Value::Str(b)) => Ok(Value::Bool(a == b)),
            (Value::Str(a), Ne, Value::Str(b)) => Ok(Value::Bool(a != b)),

            (Value::Char(a), Eq, Value::Char(b)) => Ok(Value::Bool(a == b)),
            (Value::Char(a), Ne, Value::Char(b)) => Ok(Value::Bool(a != b)),
            (Value::Char(a), Gt, Value::Char(b)) => Ok(Value::Bool(a > b)),
            (Value::Char(a), Lt, Value::Char(b)) => Ok(Value::Bool(a < b)),
            (Value::Char(a), Ge, Value::Char(b)) => Ok(Value::Bool(a >= b)),
            (Value::Char(a), Le, Value::Char(b)) => Ok(Value::Bool(a <= b)),

            // char + string / string + char => concatenation
            (Value::Char(a), Add, Value::Str(b)) => Ok(Value::Str(format!("{}{}", a, b))),
            (Value::Str(a), Add, Value::Char(b)) => Ok(Value::Str(format!("{}{}", a, b))),
            // char + char => string
            (Value::Char(a), Add, Value::Char(b)) => Ok(Value::Str(format!("{}{}", a, b))),

            (Value::List(mut a), Add, Value::List(b)) => {
                a.extend(b);
                Ok(Value::List(a))
            }

            // string + anything => concatenation
            (Value::Str(a), Add, other) => Ok(Value::Str(format!("{}{}", a, other))),
            (other, Add, Value::Str(b)) => Ok(Value::Str(format!("{}{}", other, b))),

            (l, op, r) => Err(format!(
                "runtime error: operator {:?} cannot be applied to a {} and a {}",
                op, value_type_name(&l), value_type_name(&r)
            )),
        }
    }
}

// ---------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------

const DEMO_PROGRAM: &str = r#"print 3
print "Hello World"
print 3+9
print 18*17

set a as 190 then set b as 180
print a
print b
print a+b

if a > 100, do:
    print a
if not:
    print b

set a as [1, 2, 3, 4, 5]
print a
for each in a, do:
    print each

set decimal1 as 0.1 then set decimal2 as 0.2
print decimal1
print decimal2
print decimal1+decimal2
"#;

fn run_source(src: &str) {
    let tokens = match Lexer::new(src).tokenize() {
        Ok(t) => t,
        Err(e) => {
            eprintln!("{}", e);
            process::exit(1);
        }
    };

    let program = match Parser::new(tokens).parse_program() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{}", e);
            process::exit(1);
        }
    };

    let mut interp = Interpreter::new();
    if let Err(e) = interp.run(&program) {
        eprintln!("{}", e);
        process::exit(1);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() > 1 {
        let path = &args[1];
        match fs::read_to_string(path) {
            Ok(src) => run_source(&src),
            Err(e) => {
                eprintln!("Could not read file '{}': {}", path, e);
                process::exit(1);
            }
        }
    } else {
        run_source(DEMO_PROGRAM);
    }
}