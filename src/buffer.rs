//! This module controls how primitive types are buffered in memory, both on the
//! input and the accumulator side.

/// Mutable accessor to a logical value, which may be physically split across
/// multiple memory locations
trait Assign {
    /// Kind of value that can be assigned via this accessor
    type Value;

    /// Assign a value of type T to the accessor
    fn assign(&mut self, value: Self::Value);
}

/// Type that can collect a set of values of type T from an iterator, internally
/// holding them as values of type [Self::Item].
///
/// # Safety
///
/// _trusted() methods must be guaranteed to yield exactly STREAMS items
unsafe trait Buffer<T: Copy, const STREAMS: usize>: Copy {
    /// Pre-processed version of T
    type Item: Copy;

    /// Writable accessor to an Item
    type ItemMut<'a>: Assign<Value = Self::Item> + 'a
    where
        Self: 'a;

    /// Like Default, but actually implemented for arrays of arbitrary length
    fn default() -> Self;

    /// Build a buffer from an iterator of input values
    ///
    /// # Safety
    ///
    /// `iter` must be guaranteed to yield at least STREAMS items. This function
    /// will consume STREAMS items from it.
    unsafe fn from_iter_unchecked(iter: impl Iterator<Item = T>) -> Self;

    /// Destroy the buffer if !Copy, yielding inner values in the process
    fn into_items_trusted(self) -> impl Iterator<Item = Self::Item>;

    /// Mutably borrow the inner values, yielding references to them
    fn items_mut_trusted(&mut self) -> impl Iterator<Item = Self::ItemMut<'_>>;
}

impl<T> Assign for &mut T {
    type Value = T;

    #[inline]
    fn assign(&mut self, value: T) {
        **self = value;
    }
}

// Types with native machine ALU support can be buffered into arrays
macro_rules! impl_buffer_for_primitives {
    ($($primitive:ty),*) => {$(
        // SAFETY: _trusted methods forward to array methods which trivially
        //         follow the expected property.
        unsafe impl<const STREAMS: usize> Buffer<$primitive, STREAMS> for [$primitive; STREAMS] {
            type Item = $primitive;

            type ItemMut<'a>
                = &'a mut $primitive
            where
                Self: 'a;

            #[inline]
            fn default() -> Self {
                [Default::default(); STREAMS]
            }

            #[inline]
            unsafe fn from_iter_unchecked(mut iter: impl Iterator<Item = $primitive>) -> Self {
                // SAFETY: Per function precondition
                core::array::from_fn(|_| unsafe { iter.next().unwrap_unchecked() })
            }

            #[inline]
            fn into_items_trusted(self) -> impl Iterator<Item = Self::Item> {
                self.into_iter()
            }

            #[inline]
            fn items_mut_trusted(&mut self) -> impl Iterator<Item = Self::ItemMut<'_>> {
                self.iter_mut()
            }
        }
    )*};
}
impl_buffer_for_primitives!(
    i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, isize, usize, f32, f64
);
// TODO: Also do it for supported SIMD types: fearless_simd, std::simd, pulp,
//       safe_arch... each gated behind its own feature gate.

// If a type can buffer owned values, it can buffer references, references of
// references, and so on, by recursively copying the targets.
//
// SAFETY: _trusted methods forward to another equally trusted impl
unsafe impl<'t, T: Copy, const STREAMS: usize, B: Buffer<T, STREAMS>> Buffer<&'t T, STREAMS> for B {
    type Item = B::Item;

    type ItemMut<'a>
        = B::ItemMut<'a>
    where
        Self: 'a;

    #[inline]
    fn default() -> Self {
        B::default()
    }

    #[inline]
    unsafe fn from_iter_unchecked(iter: impl Iterator<Item = &'t T>) -> Self {
        // SAFETY: copied() does not change the number of elements
        unsafe { <B as Buffer<T, STREAMS>>::from_iter_unchecked(iter.copied()) }
    }

    #[inline]
    fn into_items_trusted(self) -> impl Iterator<Item = Self::Item> {
        self.into_items_trusted()
    }

    #[inline]
    fn items_mut_trusted(&mut self) -> impl Iterator<Item = Self::ItemMut<'_>> {
        self.items_mut_trusted()
    }
}

impl<A: Assign, const N: usize> Assign for [A; N] {
    type Value = [A::Value; N];

    fn assign(&mut self, value: Self::Value) {
        for (target, value) in self.iter_mut().zip(value) {
            target.assign(value);
        }
    }
}

// If a type can buffer scalar values, then an array of such types can buffer
// arrays of scalar values in an SoA layout.
//
// SAFETY: Both _trusted() methods start from an explicit range of length STREAMS,
//         which is passed to map() which doesn't change its length.
unsafe impl<T: Copy, const STREAMS: usize, B: Buffer<T, STREAMS>, const N: usize>
    Buffer<[T; N], STREAMS> for [B; N]
{
    type Item = [B::Item; N];

    type ItemMut<'a>
        = [B::ItemMut<'a>; N]
    where
        Self: 'a;

    #[inline]
    fn default() -> Self {
        [B::default(); N]
    }

    #[inline]
    unsafe fn from_iter_unchecked(mut iter: impl Iterator<Item = [T; N]>) -> Self {
        // TODO: Collect into a [[MaybeUninit<T>; STREAMS]; N] then do a
        //       core::array::from_fn() that calls into B::from_iter_unchecked
        //       for each of the N outer array elements. Check through
        //       benchmarking or ASM analysis that the compiler can eliminate
        //       the intermediate collection.
        unimplemented!()
    }

    #[inline]
    fn into_items_trusted(self) -> impl Iterator<Item = Self::Item> {
        let mut iters = self.map(|buffer| buffer.into_items_trusted());
        (0..STREAMS).map(move |_| std::array::from_fn(|elem_idx| iters[elem_idx].next().unwrap()))
    }

    #[inline]
    fn items_mut_trusted(&mut self) -> impl Iterator<Item = Self::ItemMut<'_>> {
        let mut iters = self.each_mut().map(|buffer| buffer.items_mut_trusted());
        (0..STREAMS).map(move |_| std::array::from_fn(|elem_idx| iters[elem_idx].next().unwrap()))
    }
}

// Tuples work in an SoA layout, just like arrays
macro_rules! impl_buffer_for_tuples {
    ($(
        ($($t:ident => $b:ident),*),
    )*) => {$(
        impl<$($t: Assign),*> Assign for ($($t,)*) {
            type Value = ($($t::Value,)*);

            #[allow(non_snake_case)]
            #[inline]
            fn assign(&mut self, ($($b,)*): Self::Value) {
                let ($($t,)*) = self;
                $(
                    $t.assign($b);
                )*
            }
        }

        // Much like arrays of buffers are buffers of arrays, tuples of buffers
        // are also buffers of tuples.
        //
        // SAFETY: Both _trusted() methods start from an explicit range of
        //         length STREAMS, which is passed to map() which doesn't change
        //         its length.
        unsafe impl<const STREAMS: usize, $($t: Copy, $b: Buffer<$t, STREAMS>),*>
            Buffer<($($t,)*), STREAMS> for ($($b,)*)
        {
            type Item = ($($b::Item,)*);

            type ItemMut<'a> = ($($b::ItemMut<'a>,)*) where Self: 'a;

            #[inline]
            fn default() -> Self {
                ($($b::default(),)*)
            }

            #[inline]
            unsafe fn from_iter_unchecked(mut iter: impl Iterator<Item = ($($t,)*)>) -> Self {
                // TODO: Collect into a ([MaybeUninit<T>; STREAMS], ...) then do
                //       a core::array::from_fn() that calls into
                //       B::from_iter_unchecked for each tuple element. Check
                //       through benchmarking or ASM analysis that the compiler
                //       can eliminate the intermediate collection.
                unimplemented!()
            }

            #[allow(non_snake_case)]
            #[inline]
            fn into_items_trusted(self) -> impl Iterator<Item = Self::Item> {
                let ($($t,)*) = self;
                let ($(mut $t,)*) = ($($t.into_items_trusted(),)*);
                (0..STREAMS).map(move |_| {
                    ($($t.next().unwrap(),)*)
                })
            }

            #[allow(non_snake_case)]
            #[inline]
            fn items_mut_trusted(&mut self) -> impl Iterator<Item = Self::ItemMut<'_>> {
                let ($($t,)*) = self;
                let ($(mut $t,)*) = ($($t.items_mut_trusted(),)*);
                (0..STREAMS).map(move |_| {
                    ($($t.next().unwrap(),)*)
                })
            }
        }
    )*};
}
impl_buffer_for_tuples!(
    (T1 => B1),
    (T1 => B1, T2 => B2),
    (T1 => B1, T2 => B2, T3 => B3),
    (T1 => B1, T2 => B2, T3 => B3, T4 => B4),
    (T1 => B1, T2 => B2, T3 => B3, T4 => B4, T5 => B5),
    (T1 => B1, T2 => B2, T3 => B3, T4 => B4, T5 => B5, T6 => B6),
    (T1 => B1, T2 => B2, T3 => B3, T4 => B4, T5 => B5, T6 => B6, T7 => B7),
    (T1 => B1, T2 => B2, T3 => B3, T4 => B4, T5 => B5, T6 => B6, T7 => B7, T8 => B8),
);

// ---

// TODO: Generalize this once it's shown to work
trait Buffered<const STREAMS: usize>: Copy {
    type Buffer: Buffer<Self, STREAMS>;
}
//
// TODO: Other primitive types + SIMD
impl<const STREAMS: usize> Buffered<STREAMS> for f32 {
    type Buffer = [f32; STREAMS];
}
//
impl<const STREAMS: usize, T: Buffered<STREAMS>> Buffered<STREAMS> for &T {
    type Buffer = T::Buffer;
}
//
impl<const STREAMS: usize, T: Buffered<STREAMS>, const N: usize> Buffered<STREAMS> for [T; N] {
    type Buffer = [T::Buffer; N];
}
//
// TODO: Generalize to more tuple sizes
impl<const STREAMS: usize, T: Buffered<STREAMS>, U: Buffered<STREAMS>> Buffered<STREAMS>
    for (T, U)
{
    type Buffer = (T::Buffer, U::Buffer);
}

type X = <((&'static f32, f32), [&'static f32; 3]) as Buffered<4>>::Buffer;
const fn test(x: X) {}
const _: () = const { test((([0.0; 4], [0.0; 4]), [[0.0; 4]; 3])) };
