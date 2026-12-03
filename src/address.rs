//! Day addresses, optionally narrowed to one Part.
//!
//! A Day is always fully qualified: `YYYY/D` (e.g. `2025/2`). Append `-P` to
//! name one Part: `2025/2-1` or `2025/2-2`. Spans are not addresses.

use std::fmt;

use anyhow::{Result, bail};

use crate::aoc::Day;

/// One address on the command line: a Day, optionally one of its Parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Address {
    pub day: Day,
    pub part: Option<u8>,
}

impl Address {
    pub fn parse(value: &str) -> Result<Self> {
        let value = value.trim();
        if value.is_empty() {
            bail!("empty address");
        }

        let (year, rest) = value.split_once('/').ok_or_else(|| {
            anyhow::anyhow!("`{value}` is not an address; write a Day as YEAR/DAY, e.g. 2025/1")
        })?;
        let year = parse_year(year, value)?;

        let (day, part) = match rest.split_once('-') {
            Some((day, part)) => (
                parse_day_number(day, value)?,
                Some(parse_part_number(part, value)?),
            ),
            None => (parse_day_number(rest, value)?, None),
        };

        Ok(Self {
            day: Day::new(year, day),
            part,
        })
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.part {
            Some(part) => write!(f, "{}-{part}", self.day),
            None => write!(f, "{}", self.day),
        }
    }
}

/// Clap value parser for a Day address. A Part suffix is rejected: `init`
/// scaffolds the whole Day.
pub fn parse_day(value: &str) -> std::result::Result<Day, String> {
    match Address::parse(value) {
        Ok(Address { day, part: None }) => Ok(day),
        Ok(address) => Err(format!(
            "`{value}` names Part {}; this command takes a whole Day, e.g. {}",
            address.part.unwrap_or_default(),
            address.day
        )),
        Err(err) => Err(err.to_string()),
    }
}

/// Clap value parser accepting a Day or a Day+Part.
pub fn parse_address(value: &str) -> std::result::Result<Address, String> {
    Address::parse(value).map_err(|err| err.to_string())
}

/// Clap value parser requiring an explicit Part.
pub fn parse_part_address(value: &str) -> std::result::Result<Address, String> {
    match Address::parse(value) {
        Ok(address @ Address { part: Some(_), .. }) => Ok(address),
        Ok(address) => Err(format!(
            "`{value}` is a whole Day; name a Part, e.g. {}-1",
            address.day
        )),
        Err(err) => Err(err.to_string()),
    }
}

fn parse_year(value: &str, whole: &str) -> Result<u32> {
    if value.len() != 4 || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        bail!("`{whole}` is not an address; a year is four digits, e.g. 2025/1");
    }
    value
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid year in `{whole}`"))
}

fn parse_day_number(value: &str, whole: &str) -> Result<u32> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        bail!("`{whole}` is not an address; a Day is written YEAR/DAY, e.g. 2025/1");
    }
    let day: u32 = value
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid day in `{whole}`"))?;
    if !(1..=25).contains(&day) {
        bail!("day must be 1-25 in `{whole}`");
    }
    Ok(day)
}

fn parse_part_number(value: &str, whole: &str) -> Result<u8> {
    match value {
        "1" => Ok(1),
        "2" => Ok(2),
        _ => bail!("part must be 1 or 2 in `{whole}`"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_day_and_part_addresses() {
        assert_eq!(
            Address::parse("2025/1").unwrap(),
            Address {
                day: Day::new(2025, 1),
                part: None
            }
        );
        assert_eq!(
            Address::parse("2025/01-2").unwrap(),
            Address {
                day: Day::new(2025, 1),
                part: Some(2)
            }
        );
        assert_eq!(
            Address::parse("2015/25-1").unwrap().to_string(),
            "2015/25-1"
        );
    }

    #[test]
    fn rejects_bad_addresses() {
        assert!(Address::parse("1").is_err(), "no year");
        assert!(Address::parse("2025").is_err(), "no day");
        assert!(Address::parse("2025/26").is_err(), "day out of range");
        assert!(Address::parse("2025/1-3").is_err(), "part out of range");
        assert!(Address::parse("2025/1-").is_err(), "empty part");
    }

    #[test]
    fn init_takes_a_whole_day() {
        assert!(parse_day("2025/1").is_ok());
        let err = parse_day("2025/1-1").unwrap_err();
        assert!(err.contains("whole Day"), "{err}");
    }

    #[test]
    fn submit_requires_a_part() {
        assert!(parse_part_address("2025/1-1").is_ok());
        let err = parse_part_address("2025/1").unwrap_err();
        assert!(err.contains("name a Part"), "{err}");
    }
}
