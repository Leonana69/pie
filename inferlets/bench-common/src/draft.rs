//! Prior-plan matching operates only on previously verified output tokens.
pub fn continuation(reference: &[u32], history: &[u32], n: usize, limit: usize) -> Vec<u32> {
    if n == 0 || history.len() < n || reference.len() <= n || limit == 0 {
        return Vec::new();
    }
    let suffix = &history[history.len() - n..];
    let mut best: Option<(usize, usize)> = None;
    for start in 0..=reference.len() - n {
        let end = start + n;
        if end == reference.len() || &reference[start..end] != suffix {
            continue;
        }
        let mut matched = n;
        while matched < history.len()
            && matched < end
            && history[history.len() - matched - 1] == reference[end - matched - 1]
        {
            matched += 1;
        }
        if best.is_none_or(|(count, cursor)| matched > count || (matched == count && end > cursor))
        {
            best = Some((matched, end));
        }
    }
    best.map_or_else(Vec::new, |(_, start)| {
        reference[start..(start + limit).min(reference.len())].to_vec()
    })
}
pub fn accepted_prefix(proposals: &[u32], predictions: &[i32]) -> usize {
    proposals
        .iter()
        .zip(predictions)
        .take_while(|(p, t)| **p == **t as u32)
        .count()
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn follows_a_matching_prefix() {
        assert_eq!(
            continuation(&[10, 11, 12, 13, 14], &[10, 11], 2, 3),
            [12, 13, 14]
        );
    }
    #[test]
    fn realigns_after_differences() {
        assert_eq!(
            continuation(&[1, 2, 90, 4, 5, 6, 7], &[1, 2, 99, 4, 5], 2, 3),
            [6, 7]
        );
    }
    #[test]
    fn repeated_suffix_uses_longest_history() {
        assert_eq!(
            continuation(&[7, 1, 2, 9, 4, 1, 2, 8], &[7, 1, 2], 2, 3),
            [9, 4, 1]
        );
    }
    #[test]
    fn rejection_stops_at_first_mismatch() {
        assert_eq!(accepted_prefix(&[2, 3, 4], &[2, 9, 4, 5]), 1);
        assert_eq!(accepted_prefix(&[2, 3], &[2, 3, 7]), 2);
    }
    #[test]
    fn no_match_or_exhausted_reference() {
        assert!(continuation(&[1, 2], &[1, 2], 2, 8).is_empty());
        assert!(continuation(&[1, 2, 3], &[7, 8], 2, 8).is_empty());
    }
    #[test]
    fn respects_remaining_budget() {
        assert_eq!(continuation(&[1, 2, 3, 4, 5], &[1, 2], 2, 1), [3]);
        assert!(continuation(&[1, 2, 3], &[1, 2], 2, 0).is_empty());
    }
}
