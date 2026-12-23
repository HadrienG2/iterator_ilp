use criterion::{BenchmarkId, Criterion, Throughput};
use hwlocality::Topology;
use iterator_ilp::IteratorILP;
use rand::random;

/// A few benchmarks demonstrating the usefulness of this crate
fn criterion_benchmark(c: &mut Criterion) {
    // Probe cache capacity in unit of floats (or 32-bit numbers in general)

    let min_l1d_bytes = Topology::new()
        .unwrap()
        .cpu_cache_stats()
        .unwrap()
        .smallest_data_cache_sizes()[0];
    let min_l1d_floats = min_l1d_bytes as usize / std::mem::size_of::<f32>();
    let min_l1d_floats_pow2 = usize::BITS - min_l1d_floats.leading_zeros();

    // Although it has become a bit dated in an age where floats have algebraic
    // operations, float sum remains a decent example of how iterator_ilp can
    // improve performance of float reductions...

    sum_f32_benchmark(c, min_l1d_floats_pow2, "Iterator::sum::<f32>", |floats| {
        floats.iter().sum::<f32>()
    });
    sum_f32_benchmark(c, min_l1d_floats_pow2, "Naive loop", |floats| {
        let mut acc = 0.0;
        for &float in floats {
            acc += float;
        }
        acc
    });
    sum_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "IteratorILP::sum_ilp::<1, f32>",
        |floats| floats.iter().sum_ilp::<1, f32>(),
    );
    sum_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "IteratorILP::sum_ilp::<2, f32>",
        |floats| floats.iter().sum_ilp::<2, f32>(),
    );
    sum_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "IteratorILP::sum_ilp::<4, f32>",
        |floats| floats.iter().sum_ilp::<4, f32>(),
    );
    sum_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "IteratorILP::sum_ilp::<8, f32>",
        |floats| floats.iter().sum_ilp::<8, f32>(),
    );
    sum_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "IteratorILP::sum_ilp::<16, f32>",
        |floats| floats.iter().sum_ilp::<16, f32>(),
    );
    sum_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "IteratorILP::sum_ilp::<32, f32>",
        |floats| floats.iter().sum_ilp::<32, f32>(),
    );
    sum_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "IteratorILP::sum_ilp::<64, f32>",
        |floats| floats.iter().sum_ilp::<64, f32>(),
    );

    // ...while dot product demonstrates how iterator_ilp v2 finally overcame
    // the issues that v1 had with respect to tuples of inputs.

    dot_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "f32 dot with Iterator::fold()",
        |xs, ys| xs.iter().zip(ys).fold(0.0, |acc, (x, y)| acc + x * y),
    );
    dot_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "f32 dot with IteratorILP::fold_ilp::<1, _>()",
        |xs, ys| {
            (xs.iter().zip(ys)).fold_ilp::<1, _>(
                0.0,
                |acc, (x, y)| acc + x * y,
                |acc1, acc2| acc1 + acc2,
            )
        },
    );
    dot_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "f32 dot with IteratorILP::fold_ilp::<2, _>()",
        |xs, ys| {
            (xs.iter().zip(ys)).fold_ilp::<2, _>(
                0.0,
                |acc, (x, y)| acc + x * y,
                |acc1, acc2| acc1 + acc2,
            )
        },
    );
    dot_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "f32 dot with IteratorILP::fold_ilp::<4, _>()",
        |xs, ys| {
            (xs.iter().zip(ys)).fold_ilp::<4, _>(
                0.0,
                |acc, (x, y)| acc + x * y,
                |acc1, acc2| acc1 + acc2,
            )
        },
    );
    dot_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "f32 dot with IteratorILP::fold_ilp::<8, _>()",
        |xs, ys| {
            (xs.iter().zip(ys)).fold_ilp::<8, _>(
                0.0,
                |acc, (x, y)| acc + x * y,
                |acc1, acc2| acc1 + acc2,
            )
        },
    );
    dot_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "f32 dot with IteratorILP::fold_ilp::<16, _>()",
        |xs, ys| {
            (xs.iter().zip(ys)).fold_ilp::<16, _>(
                0.0,
                |acc, (x, y)| acc + x * y,
                |acc1, acc2| acc1 + acc2,
            )
        },
    );
    dot_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "f32 dot with IteratorILP::fold_ilp::<32, _>()",
        |xs, ys| {
            (xs.iter().zip(ys)).fold_ilp::<32, _>(
                0.0,
                |acc, (x, y)| acc + x * y,
                |acc1, acc2| acc1 + acc2,
            )
        },
    );
    dot_f32_benchmark(
        c,
        min_l1d_floats_pow2,
        "f32 dot with IteratorILP::fold_ilp::<64, _>()",
        |xs, ys| {
            (xs.iter().zip(ys)).fold_ilp::<64, _>(
                0.0,
                |acc, (x, y)| acc + x * y,
                |acc1, acc2| acc1 + acc2,
            )
        },
    );
}

/// Common logic to all "sum floats" benchmarks
fn sum_f32_benchmark(
    c: &mut Criterion,
    min_l1d_floats_pow2: u32,
    name: &str,
    mut sum: impl FnMut(&[f32]) -> f32,
) {
    let mut group = c.benchmark_group(name);
    for size_pow2 in (min_l1d_floats_pow2 - 2)..=min_l1d_floats_pow2 {
        let num_floats = 2usize.pow(size_pow2);
        let mut floats = std::iter::repeat_with(random)
            .take(num_floats)
            .collect::<Vec<_>>();

        group.throughput(Throughput::Elements(num_floats as u64));
        group.bench_function(BenchmarkId::from_parameter(num_floats), |b| {
            b.iter(|| {
                std::hint::black_box(&mut floats);
                std::hint::black_box(sum(&floats[..]))
            });
        });
    }
    group.finish();
}

/// Common logic to all "float dot products" benchmarks
fn dot_f32_benchmark(
    c: &mut Criterion,
    min_l1d_floats_pow2: u32,
    name: &str,
    mut dot: impl FnMut(&[f32], &[f32]) -> f32,
) {
    let mut group = c.benchmark_group(name);
    for size_pow2 in (min_l1d_floats_pow2 - 2)..=min_l1d_floats_pow2 {
        let num_floats = 2usize.pow(size_pow2);
        assert!(num_floats >= 2);
        let mut floats = std::iter::repeat_with(random)
            .take(num_floats)
            .collect::<Vec<_>>();
        let (xs, ys) = floats.split_at_mut(num_floats / 2);
        assert_eq!(xs.len(), ys.len());

        group.throughput(Throughput::Elements(num_floats as u64));
        group.bench_function(BenchmarkId::from_parameter(num_floats), |b| {
            b.iter(|| {
                std::hint::black_box(&mut xs[..]);
                std::hint::black_box(&mut ys[..]);
                dot(xs, ys)
            });
        });
    }
    group.finish();
}

// Criterion boilerplate
criterion::criterion_group!(benches, criterion_benchmark);
criterion::criterion_main!(benches);
