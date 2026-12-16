use blitz_core::{Action, GameConfig, GameState};
use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn play_single_random_game(seed: u64) -> u32 {
    let mut game = GameState::new(seed, GameConfig::default());
    let mut policy_rng = ChaCha8Rng::seed_from_u64(seed.wrapping_mul(6364136223846793005).wrapping_add(1));

    while let Some(slot) = game.current_slot() {
        let p0 = slot.active_players[0];
        let p1 = slot.active_players[1];

        let m0 = game.legal_moves(p0);
        let a0 = if m0.is_empty() {
            Action::Pass
        } else {
            Action::Move(m0[policy_rng.gen_range(0..m0.len())])
        };

        let m1 = game.legal_moves(p1);
        let a1 = if m1.is_empty() {
            Action::Pass
        } else {
            Action::Move(m1[policy_rng.gen_range(0..m1.len())])
        };

        game.step([(p0, a0), (p1, a1)]).expect("valid random move");
    }

    game.turn_count()
}

fn bench_headless_games(c: &mut Criterion) {
    let mut group = c.benchmark_group("blitz_core");
    group.throughput(Throughput::Elements(1));

    let mut seed = 1u64;
    group.bench_function("full_random_game", |b| {
        b.iter(|| {
            seed = seed.wrapping_add(1);
            black_box(play_single_random_game(black_box(seed)))
        })
    });

    group.bench_function("observe_canonical_initial", |b| {
        let game = GameState::new(42, GameConfig::default());
        b.iter(|| black_box(game.observe_canonical(black_box(blitz_core::PlayerId::P1))))
    });

    group.finish();
}

criterion_group!(benches, bench_headless_games);
criterion_main!(benches);
