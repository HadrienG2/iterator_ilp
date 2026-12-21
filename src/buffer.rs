//! This module controls how primitive types are buffered in memory, both on the
//! input and the accumulator side.

/// Individual buffer storage element
pub trait Element: Item + 'static {
    /// Like Default, but implemented for arrays of arbitrary length
    fn default() -> Self;
}

/// Conversion from an input iterator item to a buffer storage element
pub trait FromItem<I: Item>: Element {
    /// Build a storage element from an input iterator item
    fn from_item(item: I) -> Self;
}
//
// FIXME: At the time of writing, cannot write this identity using a blanket
//        impl as the compiler believes that it conflicts with the one below.
/* impl<E: Element> FromItem<E> for E {
    fn from_item(item: E) -> Self {
        item
    }
}*/
//
// References are buffered as owned values, otherwise failure from the compiler
// to dereference them will result in poor "gather" SIMD codegen.
impl<I: Item, E: Element + FromItem<I>> FromItem<&I> for E {
    #[inline]
    fn from_item(item: &I) -> Self {
        <E as FromItem<I>>::from_item(*item)
    }
}

/// Mutable accessor to a buffer storage elements, which may be physically split
/// across multiple storage locations
pub trait ElementMut {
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
/// _unchecked() methods must consume exactly STREAMS items and _trusted()
/// methods must yield exactly STREAMS items.
//
// FIXME: STREAMS should be an associated const, not a const parameter, but at
//        the time of writing the Rust trait system cannot express that multiple
//        types have their associated const set to the same value, and we need
//        that for the tuple implementation.
pub unsafe trait Buffer<const STREAMS: usize>: Copy {
    /// Individual buffer storage element
    type Element: Element;

    /// Mutable accessor to an Element
    type ElementMut<'a>: ElementMut<Target = Self::Element> + 'a
    where
        Self: 'a;

    /// Re-export STREAMS constant
    const STREAMS: usize = STREAMS;

    /// Like Default, but implemented for arrays of arbitrary length
    ///
    /// Must not be implemented using from_elements_unchecked() because it is a
    /// building block of the default implementation of
    /// from_elements_unchecked().
    fn default() -> Self;

    /// Build a buffer from STREAMS copies of a certain item that is convertible
    /// to its storage element type
    #[inline]
    fn from_repeated_element(element: Self::Element) -> Self {
        // SAFETY: core::iter::repeat() yields an infinite number of items and
        //         therefore is trivially guaranteed to yield STREAMS items.
        unsafe { Self::from_elements_unchecked(core::iter::repeat(element)) }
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
        It::Item: Item,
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

    /// Read the n-th element of a buffer
    #[inline]
    fn element(self, index: usize) -> Self::Element {
        self.elements_trusted().nth(index).unwrap()
    }

    /// Mutably borrow the n-th element of a buffer
    #[inline]
    fn element_mut(&mut self, index: usize) -> Self::ElementMut<'_> {
        self.elements_mut_trusted().nth(index).unwrap()
    }

    /// "Consume" the buffer (since it's Copy, it can actually still be used),
    /// yielding STREAMS inner elements in the process
    fn elements_trusted(self) -> impl Iterator<Item = Self::Element>;

    /// Mutably borrow the inner elements, yielding references to them
    fn elements_mut_trusted(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>>;
}

/// Buffering strategy for a particular input item type
pub trait Item: Copy {
    /// Owned version of Self used during processing
    type Owned: Element + FromItem<Self>;

    /// Convert the current iterator item to an owned version of itself
    fn to_owned(self) -> Self::Owned {
        Self::Owned::from_item(self)
    }

    /// Buffer of STREAMS owned instances of Self
    type Buffer<const STREAMS: usize>: Buffer<STREAMS, Element = Self::Owned>;
}
//
// References are buffered as owned values
impl<I: Item> Item for &I {
    type Owned = I::Owned;
    type Buffer<const STREAMS: usize> = I::Buffer<STREAMS>;
}

/// Owned version of a particular item type
pub type Owned<I> = <I as Item>::Owned;

/// Accumulatos must be owned values
pub trait Accumulator: Item<Owned = Self> {}
//
impl<I: Item<Owned = I>> Accumulator for I {}

/// Buffer for a particular item type and number of ILP streams
pub type BufferOf<I, const STREAMS: usize> = <I as Item>::Buffer<STREAMS>;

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

        impl FromItem<$primitive> for $primitive {
            fn from_item(item: Self) -> Self {
                item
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
            fn default() -> Self {
                [Default::default(); STREAMS]
            }

            #[inline]
            unsafe fn from_elements_unchecked(mut iter: impl Iterator<Item = $primitive>) -> Self {
                // SAFETY: core::array::from_fn will pull STREAMS elements, and
                //         per function precondition iter is guaranteed to yield
                //         at least STREAMS elements.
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

        impl Item for $primitive {
            type Owned = $primitive;
            type Buffer<const STREAMS: usize> = [$primitive; STREAMS];
        }
    )*};
}
impl_buffer_for_primitives!(
    bool, i8, u8, i16, u16, i32, u32, i64, u64, i128, u128, isize, usize, f32, f64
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

impl<I: Item, E: Element + FromItem<I>, const N: usize> FromItem<[I; N]> for [E; N] {
    fn from_item(item: [I; N]) -> [E; N] {
        item.map(<E as FromItem<I>>::from_item)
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

// SAFETY: Both _trusted() methods start from an explicit range of length STREAMS,
//         which is passed to map() which doesn't change its length.
unsafe impl<const STREAMS: usize, B: Buffer<STREAMS>, const N: usize> Buffer<STREAMS> for [B; N] {
    type Element = [B::Element; N];

    type ElementMut<'a>
        = [B::ElementMut<'a>; N]
    where
        Self: 'a;

    #[inline]
    fn default() -> Self {
        [Buffer::default(); N]
    }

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

impl<I: Item, const N: usize> Item for [I; N] {
    type Owned = [I::Owned; N];
    type Buffer<const STREAMS: usize> = [I::Buffer<STREAMS>; N];
}

// === Tuples of supported types are bufferred into a tuple of buffers ===
//
// This is exactly the same idea as for arrays, but with heterogeneous
// conditions.

// Tuples work in an SoA layout, just like arrays
macro_rules! impl_buffer_for_tuples {
    ($(
        ($($t:ident.$u:ident),*),
    )*) => {$(
        impl<$($t: Element),*> Element for ($($t,)*) {
            fn default() -> Self {
                ($($t::default(),)*)
            }
        }

        impl<$($t: Item, $u: FromItem<$t>),*> FromItem<($($t,)*)> for ($($u,)*) {
            #[allow(non_snake_case)]
            fn from_item(($($t,)*): ($($t,)*)) -> ($($u,)*) {
                ($(<$u as FromItem<$t>>::from_item($t),)*)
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
            fn write(&mut self, ($($u,)*): Self::Target) {
                let ($($t,)*) = self;
                $(
                    $t.write($u);
                )*
            }
        }

        // SAFETY: Both _trusted() methods start from an explicit range of
        //         length STREAMS, which is passed to map() which doesn't change
        //         its length.
        unsafe impl<const STREAMS: usize, $($u: Buffer<STREAMS>),*> Buffer<STREAMS> for ($($u,)*) {
            type Element = ($($u::Element,)*);

            type ElementMut<'a> = ($($u::ElementMut<'a>,)*) where Self: 'a;

            #[inline]
            fn default() -> Self {
                ($(<$u as Buffer<STREAMS>>::default(),)*)
            }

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

        impl<$($t: Item),*> Item for ($($t,)*) {
            type Owned = ($($t::Owned,)*);
            type Buffer<const STREAMS: usize> = ($($t::Buffer<STREAMS>,)*);
        }
    )*};
}
impl_buffer_for_tuples!(
    (T1.U1),
    (T1.U1, T2.U2),
    (T1.U1, T2.U2, T3.U3),
    (T1.U1, T2.U2, T3.U3, T4.U4),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8),
);

// === Options are buffered as arrays of discriminants and values ===

impl<E: Element> Element for Option<E> {
    fn default() -> Self {
        None
    }
}

impl<I: Item, E: FromItem<I>> FromItem<Option<I>> for Option<E> {
    fn from_item(item: Option<I>) -> Option<E> {
        item.map(FromItem::from_item)
    }
}

pub struct OptionMut<'a, EM: ElementMut> {
    present: &'a mut bool,
    value: EM,
}

impl<'a, EM: ElementMut> ElementMut for OptionMut<'a, EM> {
    type Target = Option<EM::Target>;

    fn read(&self) -> Self::Target {
        self.present.then(|| self.value.read())
    }

    fn write(&mut self, value: Self::Target) {
        if let Some(value) = value {
            *self.present = true;
            self.value.write(value);
        } else {
            *self.present = false;
        }
    }
}

#[derive(Copy, Clone)]
pub struct OptionBuffer<const STREAMS: usize, B: Buffer<STREAMS>> {
    presence: [bool; STREAMS],
    values: B,
}

// SAFETY: Both trusted methods start from a zip of iterators over arrays and
//         buffers of length STREAMS, which are both trusted to have length
//         STREAMS, and only apply homogeneous zips and maps which don't change
//         this length.
unsafe impl<const STREAMS: usize, B: Buffer<STREAMS>> Buffer<STREAMS> for OptionBuffer<STREAMS, B> {
    type Element = Option<B::Element>;

    type ElementMut<'a>
        = OptionMut<'a, B::ElementMut<'a>>
    where
        Self: 'a;

    #[inline]
    fn default() -> Self {
        OptionBuffer {
            presence: [false; STREAMS],
            values: Buffer::<STREAMS>::default(),
        }
    }

    #[inline]
    fn elements_trusted(self) -> impl Iterator<Item = Self::Element> {
        (self
            .presence
            .into_iter()
            .zip(self.values.elements_trusted()))
        .map(|(present, value)| present.then_some(value))
    }

    #[inline]
    fn elements_mut_trusted(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
        (self
            .presence
            .iter_mut()
            .zip(self.values.elements_mut_trusted()))
        .map(|(present, value)| OptionMut { present, value })
    }
}

impl<I: Item> Item for Option<I> {
    type Owned = Option<I::Owned>;
    type Buffer<const STREAMS: usize> = OptionBuffer<STREAMS, I::Buffer<STREAMS>>;
}

// ---

// TODO: Add more tests after modularizing
type X = <((&'static &'static f32, f32), [Option<&'static f32>; 3]) as Item>::Buffer<4>;
const fn test(_: X) {}
const _: () = const {
    test((
        ([0.0; 4], [0.0; 4]),
        [OptionBuffer {
            presence: [false; 4],
            values: [0.0; 4],
        }; 3],
    ))
};
