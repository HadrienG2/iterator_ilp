//! This module controls how primitive types are buffered in memory, both on the
//! input and the accumulator side.

/// Individual buffer storage element
trait Element: Copy + 'static {
    /// Like Default, but implemented for arrays of arbitrary length
    fn default() -> Self;
}

/// Conversion from an input iterator item to a buffer storage element
trait FromItem<Item: Copy>: Element {
    /// Build a storage element from an input iterator item
    fn from_item(item: Item) -> Self;
}
//
impl<E: Element> FromItem<E> for E {
    #[inline]
    fn from_item(item: E) -> Self {
        item
    }
}
//
// References are buffered as owned values, otherwise failure from the compiler
// to dereference them will result in poor "gather" SIMD codegen.
impl<E: Element> FromItem<&E> for E {
    #[inline]
    fn from_item(item: &E) -> Self {
        *item
    }
}

/// Mutable accessor to a buffer storage elements, which may be physically split
/// across multiple storage locations
trait ElementMut {
    /// Kind of Element that can be read or written via this accessor
    type Target: Element;

    /// Read the current value of this storage element
    fn read(&self) -> Self::Target;

    /// Assign a new value to this storage element
    fn write(&mut self, value: Self::Target);
}

/// Collection of STREAMS storage elements that can be collected from an
/// iterator, then later accessed by value or mutable reference.
///
/// # Safety
///
/// _trusted() methods must be guaranteed to yield exactly STREAMS items
//
// FIXME: STREAMS should be an associated const, not a const parameter, but at
//        the time of writing the Rust trait system cannot express that multiple
//        types have their associated const set to the same value, and we need
//        that for the tuple implementation.
unsafe trait Buffer<const STREAMS: usize>: Copy {
    /// Individual buffer storage element
    type Element: Element;

    /// Mutable accessor to an Element
    type ElementMut<'a>: ElementMut<Target = Self::Element> + 'a
    where
        Self: 'a;

    /// Like Default, but implemented for arrays of arbitrary length
    #[inline]
    fn default() -> Self {
        // SAFETY: core::iter::repeat() yields an infinite number of items and
        //         therefore is trivially guaranteed to yield STREAMS items.
        unsafe { Self::from_elements_unchecked(core::iter::repeat(Element::default())) }
    }

    /// Build a buffer from an iterator of items that are convertible to its
    /// storage element type.
    ///
    /// # Safety
    ///
    /// Same as from_elements_unchecked().
    #[inline]
    unsafe fn from_items_unchecked<It: Iterator>(iter: It) -> Self
    where
        It::Item: Copy,
        Self::Element: FromItem<It::Item>,
    {
        // SAFETY: Per safety contract
        unsafe { Self::from_elements_unchecked(iter.map(Self::Element::from_item)) }
    }

    /// Build a buffer from an iterator of pre-processed elements
    ///
    /// # Safety
    ///
    /// `iter` must be guaranteed to yield at least STREAMS elements. This
    /// function will consume exactly STREAMS elements from it.
    #[inline]
    unsafe fn from_elements_unchecked(mut iter: impl Iterator<Item = Self::Element>) -> Self {
        // TODO: Check codegen to see if MaybeUninit support is needed
        let mut result = Self::default();
        for mut output in result.elements_mut_trusted() {
            // SAFETY: elements_mut_trusted() is trusted to yield exactly
            //         STREAMS outputs, so this block will be called STREAMS
            //         times. And iter is trusted to yield >= STREAMS inputs.
            let input = unsafe { iter.next().unwrap_unchecked() };
            Self::ElementMut::<'_>::write(&mut output, input);
        }
        result
    }

    /// "Consume" the buffer (since it's Copy, it can actually still be used),
    /// yielding STREAMS inner elements in the process
    fn elements_trusted(self) -> impl Iterator<Item = Self::Element>;

    /// Mutably borrow the inner elements, yielding references to them
    fn elements_mut_trusted(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>>;
}

// === Types with native machine support are buffered into contiguous arrays ===
//
// This enables autovectorization and is otherwise generally good for machine
// performance due to spatial locality considerations.

impl<E: Element> ElementMut for &mut E {
    type Target = E;

    #[inline]
    fn read(&self) -> E {
        **self
    }

    #[inline]
    fn write(&mut self, value: E) {
        **self = value;
    }
}

macro_rules! impl_buffer_for_primitives {
    ($($primitive:ty),*) => {$(
        impl Element for $primitive {
            fn default() -> $primitive {
                Default::default()
            }
        }

        // SAFETY: _trusted methods forward to array methods which trivially
        //         follow the expected property.
        unsafe impl<const STREAMS: usize> Buffer<STREAMS> for [$primitive; STREAMS] {
            type Element = $primitive;

            type ElementMut<'a>
                = &'a mut $primitive
            where
                Self: 'a;

            #[inline]
            unsafe fn from_elements_unchecked(mut iter: impl Iterator<Item = $primitive>) -> Self {
                // SAFETY: Per function precondition
                core::array::from_fn(|_| unsafe { iter.next().unwrap_unchecked() })
            }

            #[inline]
            fn elements_trusted(self) -> impl Iterator<Item = $primitive> {
                self.into_iter()
            }

            #[inline]
            fn elements_mut_trusted(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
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

// === Arrays of supported types are bufferred into an array of buffers ===
//
// This SoA layout ensures that good performances obtained from the contiguous
// layout of machine scalars is not lost when processing collections of such
// scalars, as long

impl<E: Element, const N: usize> Element for [E; N] {
    fn default() -> Self {
        [E::default(); N]
    }
}

impl<EM: ElementMut, const N: usize> ElementMut for [EM; N] {
    type Target = [EM::Target; N];

    fn read(&self) -> Self::Target {
        let mut iter = self.iter();
        std::array::from_fn(|_| iter.next().unwrap().read())
    }

    fn write(&mut self, value: Self::Target) {
        for (target, value) in self.iter_mut().zip(value) {
            target.write(value);
        }
    }
}

// If a type can buffer scalar values, then an array of such types can buffer
// arrays of scalar values in an SoA layout.
//
// SAFETY: Both _trusted() methods start from an explicit range of length STREAMS,
//         which is passed to map() which doesn't change its length.
unsafe impl<const STREAMS: usize, B: Buffer<STREAMS>, const N: usize> Buffer<STREAMS> for [B; N] {
    type Element = [B::Element; N];

    type ElementMut<'a>
        = [B::ElementMut<'a>; N]
    where
        Self: 'a;

    #[inline]
    fn elements_trusted(self) -> impl Iterator<Item = Self::Element> {
        let mut iters = self.map(|buffer| buffer.elements_trusted());
        (0..STREAMS).map(move |_| std::array::from_fn(|elem_idx| iters[elem_idx].next().unwrap()))
    }

    #[inline]
    fn elements_mut_trusted(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
        let mut iters = self.each_mut().map(|buffer| buffer.elements_mut_trusted());
        (0..STREAMS).map(move |_| std::array::from_fn(|elem_idx| iters[elem_idx].next().unwrap()))
    }
}

// === Tuples of supported types are bufferred into a tuple of buffers ===
//
// This is exactly the same idea as for arrays, but with heterogeneous
// conditions.

// Tuples work in an SoA layout, just like arrays
macro_rules! impl_buffer_for_tuples {
    ($(
        ($($t:ident => $b:ident),*),
    )*) => {$(
        impl<$($t: Element),*> Element for ($($t,)*) {
            fn default() -> Self {
                ($($t::default(),)*)
            }
        }

        impl<$($t: ElementMut),*> ElementMut for ($($t,)*) {
            type Target = ($($t::Target,)*);

            #[allow(non_snake_case)]
            #[inline]
            fn read(&self) -> Self::Target {
                let ($($t,)*) = self;
                ($($t.read(),)*)
            }

            #[allow(non_snake_case)]
            #[inline]
            fn write(&mut self, ($($b,)*): Self::Target) {
                let ($($t,)*) = self;
                $(
                    $t.write($b);
                )*
            }
        }

        // Much like arrays of buffers are buffers of arrays, tuples of buffers
        // are also buffers of tuples.
        //
        // SAFETY: Both _trusted() methods start from an explicit range of
        //         length STREAMS, which is passed to map() which doesn't change
        //         its length.
        unsafe impl<const STREAMS: usize, $($b: Buffer<STREAMS>),*> Buffer<STREAMS> for ($($b,)*) {
            type Element = ($($b::Element,)*);

            type ElementMut<'a> = ($($b::ElementMut<'a>,)*) where Self: 'a;

            #[allow(non_snake_case)]
            #[inline]
            fn elements_trusted(self) -> impl Iterator<Item = Self::Element> {
                let ($($t,)*) = self;
                let ($(mut $t,)*) = ($($t.elements_trusted(),)*);
                (0..STREAMS).map(move |_| {
                    ($($t.next().unwrap(),)*)
                })
            }

            #[allow(non_snake_case)]
            #[inline]
            fn elements_mut_trusted(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
                let ($($t,)*) = self;
                let ($(mut $t,)*) = ($($t.elements_mut_trusted(),)*);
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

// TODO: Implement support for Option too, as an array of

// ---

// TODO: Generalize this once it's shown to work, by moving it upwards alongside
//       the matching Buffer implementations. Add docs.
trait Buffered: Copy {
    type Buffer<const STREAMS: usize>: Buffer<STREAMS>;
    /* TODO: Once the Rust type system supports it, add...

    where
    for<const STREAMS: usize> Self::Buffer<STREAMS>::Element: FromItem<Self>;*/
}
//
// TODO: Other primitive types + SIMD
impl Buffered for f32 {
    type Buffer<const STREAMS: usize> = [f32; STREAMS];
}
//
impl<T: Buffered> Buffered for &T {
    type Buffer<const STREAMS: usize> = T::Buffer<STREAMS>;
}
//
impl<T: Buffered, const N: usize> Buffered for [T; N] {
    type Buffer<const STREAMS: usize> = [T::Buffer<STREAMS>; N];
}
//
// TODO: Generalize to more tuple sizes
impl<T: Buffered, U: Buffered> Buffered for (T, U) {
    type Buffer<const STREAMS: usize> = (T::Buffer<STREAMS>, U::Buffer<STREAMS>);
}

type X = <((&'static f32, f32), [&'static f32; 3]) as Buffered>::Buffer<4>;
const fn test(_: X) {}
const _: () = const { test((([0.0; 4], [0.0; 4]), [[0.0; 4]; 3])) };
