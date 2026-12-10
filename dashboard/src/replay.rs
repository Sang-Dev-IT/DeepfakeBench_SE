//! Pacing for replaying a recorded run.

use std::time::Duration;

pub const MIN_SPEED: f64 = 0.1;
pub const MAX_SPEED: f64 = 100.0;
const MIN_GAP_SECS: f64 = 0.01;
const MAX_GAP_SECS: f64 = 0.5;

pub fn clamp_speed(speed: f64) -> f64 {
    speed.clamp(MIN_SPEED, MAX_SPEED)
}

/// Pause before emitting an event recorded `ts - prev_ts` seconds after the previous one.
/// Real gaps are squeezed into 10ms..500ms so a run recorded over hours still replays
/// at a watchable pace, then divided by the speed factor.
pub fn delay_between(prev_ts: f64, ts: f64, speed: f64) -> Duration {
    let gap = (ts - prev_ts).clamp(MIN_GAP_SECS, MAX_GAP_SECS);
    Duration::from_secs_f64(gap / clamp_speed(speed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_is_clamped_both_ways() {
        assert_eq!(delay_between(0.0, 0.0, 1.0), Duration::from_secs_f64(0.01));
        assert_eq!(
            delay_between(0.0, 3600.0, 1.0),
            Duration::from_secs_f64(0.5)
        );
        // out-of-order timestamps behave like a minimal gap, never panic
        assert_eq!(delay_between(10.0, 5.0, 1.0), Duration::from_secs_f64(0.01));
    }

    #[test]
    fn speed_scales_and_is_clamped() {
        assert_eq!(delay_between(0.0, 0.2, 2.0), Duration::from_secs_f64(0.1));
        assert_eq!(
            delay_between(0.0, 0.2, 1e9),
            Duration::from_secs_f64(0.2 / MAX_SPEED)
        );
        assert_eq!(
            delay_between(0.0, 0.2, 0.0),
            Duration::from_secs_f64(0.2 / MIN_SPEED)
        );
    }
}
