//! Shared civil-date validation for time-station decoders.

/// Number of days in `month` of `year` (Gregorian leap-year rules).
pub(crate) fn days_in_month(year: u32, month: u32) -> Option<u32> {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => Some(31),
        4 | 6 | 9 | 11 => Some(30),
        2 => Some(if year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)) {
            29
        } else {
            28
        }),
        _ => None,
    }
}

/// True when `year-month-day` is a real calendar date.
pub(crate) fn valid_civil_date(year: u32, month: u32, day: u32) -> bool {
    days_in_month(year, month).is_some_and(|max| (1..=max).contains(&day))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_impossible_dates_and_accepts_leap_days() {
        assert!(valid_civil_date(2024, 2, 29));
        assert!(!valid_civil_date(2023, 2, 29));
        assert!(!valid_civil_date(2024, 2, 30));
        assert!(!valid_civil_date(2024, 4, 31));
        assert!(!valid_civil_date(2024, 0, 1));
        assert!(valid_civil_date(2000, 2, 29));
        assert!(!valid_civil_date(1900, 2, 29));
    }
}
