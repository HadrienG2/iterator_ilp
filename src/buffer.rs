//! This module controls how primitive types are buffered in memory, both on the
//! input and the accumulator side.

use core::mem::MaybeUninit;

/// Individual buffer storage element
///
/// This is an owned value of a type that is either a primitive machine type
/// (boolean, integer, float, SIMD vector), or a recursive combination of
/// arrays, tuples, and options of such types.
///
/// By restricting itself to such types, IteratorILP can enjoy a much more
/// performant and ergonomic implementation.
#[doc(hidden)]
pub trait Element: Item {}
//
impl<I: Item> Element for I {}

/// Process through which an input iterator item is turned into a storage
/// element of an IteratorILP buffer.
///
/// All supported Element types implement FromItem<Self>, but at the time of
/// writing the Rust trait system does not let us express this property at the
/// type system level so that you can rely on it.
#[doc(hidden)]
pub trait FromItem<I: Item>: Element {
    /// Build a storage element from an input iterator item
    fn from_item(item: I) -> Self;
}
// HACK: Disabling this to allow references to be buffered
/*//
// References are buffered as owned values, as otherwise failure from the
// compiler to dereference them would result in poor "gather" SIMD codegen.
impl<I: Item, E: Element + FromItem<I>> FromItem<&I> for E {
    #[inline]
    fn from_item(item: &I) -> Self {
        <E as FromItem<I>>::from_item(*item)
    }
}*/

/// Read-only access to a possibly-uninitialized logical buffer storage element,
/// which be split across multiple physical locations in memory.
///
/// Only safe to use after [`ElementWrite`] has been used to initialize the
/// corresponding storage element.
///
/// Used in isolation for uninitialized storage elements, before switching to an
/// [`ElementRead`] typestate which exposes safe readout if the elements get in
/// a state where they are guaranteed to be initialized.
#[doc(hidden)]
pub trait ElementAssumeInit {
    /// Kind of Element that can be read via this accessor, and written via its
    /// [`ElementWrite`] subtrait.
    type Target: Element;

    /// Read the current value of this storage element
    ///
    /// # Safety
    ///
    /// This is only safe to call if write() has been called at least once on
    /// this element previously.
    unsafe fn assume_init(&self) -> Self::Target;
}

/// Write access to a possibly-uninitialized logical buffer storage element,
/// which may be split across multiple physical locations in memory.
#[doc(hidden)]
pub trait ElementWrite: ElementAssumeInit {
    /// Assign a new value to this storage element
    fn write(&mut self, value: Self::Target);
}

/// Extension of [`ElementAssumeInit`] that also allows safe readout.
///
/// Represents logical buffer storage elements which are guaranteed to be
/// initialized at compile time.
#[doc(hidden)]
pub trait ElementRead: ElementAssumeInit {
    /// Read the current value of this storage element
    fn read(&self) -> Self::Target;
}

/// Uninitialized version of a [`Buffer`] type
///
/// # Safety
///
/// `elements_assume_init()` and `elements_write()` must yield read and write
/// access to the same `STREAMS` inner elements, at the exclusion of any other
/// memory location.
#[doc(hidden)]
pub unsafe trait MaybeUninitBuffer<const STREAMS: usize, B: Buffer<STREAMS>>: Copy {
    /// Set up an uninitialized buffer
    fn uninit() -> Self;

    /// Read-only access to an element
    type ElementAssumeInit<'a>: ElementAssumeInit<Target = B::Element> + 'a
    where
        Self: 'a;

    /// Get read-only access to the inner elements
    fn elements_assume_init(&self) -> impl Iterator<Item = Self::ElementAssumeInit<'_>>;

    /// Read-write access to an element
    type ElementWrite<'a>: ElementWrite<Target = B::Element> + 'a
    where
        Self: 'a;

    /// Get read-write access to the inner elements
    fn elements_write(&mut self) -> impl Iterator<Item = Self::ElementWrite<'_>>;

    /// Assume all elements have been initialized and yield the result
    ///
    /// # Safety
    ///
    /// All elements must have been initialized by iterating through them using
    /// elements_write() and writing to each of them at least once.
    unsafe fn assume_init(self) -> B;
}

type MaybeUninitOf<const STREAMS: usize, B> = <B as Buffer<STREAMS>>::MaybeUninit;

type ElementAssumeInitOf<'a, const STREAMS: usize, B> =
    <MaybeUninitOf<STREAMS, B> as MaybeUninitBuffer<STREAMS, B>>::ElementAssumeInit<'a>;

type ElementWriteOf<'a, const STREAMS: usize, B> =
    <MaybeUninitOf<STREAMS, B> as MaybeUninitBuffer<STREAMS, B>>::ElementWrite<'a>;

/// Collection of STREAMS storage elements that can be collected from an
/// iterator, then later accessed by value or mutable reference.
///
/// # Safety
///
/// from_xyz_unchecked() methods must consume exactly STREAMS items, while
/// elements() and elements_mut() methods must yield exactly STREAMS items.
//
// FIXME: STREAMS should be an associated const, not a const parameter, but at
//        the time of writing the Rust trait system cannot express that multiple
//        types have their associated const set to the same value, and we need
//        that for the tuple implementation.
#[doc(hidden)]
pub unsafe trait Buffer<const STREAMS: usize>: Copy {
    /// Individual buffer storage element
    type Element: Element;

    /// Mutable accessor to an inner element
    type ElementMut<'a>: ElementRead<Target = Self::Element>
        + ElementWrite<Target = Self::Element>
        + 'a
    where
        Self: 'a;

    /// Uninitialized version of this buffer
    type MaybeUninit: MaybeUninitBuffer<STREAMS, Self>;

    /// Build a buffer from STREAMS copies of a storage element
    #[inline]
    fn from_repeated_element(element: Self::Element) -> Self {
        // SAFETY: core::iter::repeat() yields an infinite number of items and
        //         therefore is trivially guaranteed to yield STREAMS items.
        unsafe { Self::from_elements_unchecked(core::iter::repeat(element)) }
    }

    /// Build a buffer from an iterator of pre-processed elements
    ///
    /// # Safety
    ///
    /// `iter` must be guaranteed to yield at least STREAMS elements. This
    /// function is guaranteed to consume exactly STREAMS elements from it.
    #[inline]
    unsafe fn from_elements_unchecked(mut iter: impl Iterator<Item = Self::Element>) -> Self {
        let mut result = Self::MaybeUninit::uninit();
        for mut output in result.elements_write() {
            // SAFETY: elements_write() is trusted to yield exactly STREAMS
            //         outputs, so this block will be called STREAMS times. And
            //         iter is trusted to yield >= STREAMS inputs.
            let input = unsafe { iter.next().unwrap_unchecked() };
            output.write(input);
        }
        // SAFETY: All elements have been initialized above
        unsafe { result.assume_init() }
    }

    /// Build a buffer from iterator items that are convertible to its storage
    /// element type via [`FromItem`].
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

    /// Read the n-th element of a buffer
    #[inline]
    fn element(&self, index: usize) -> Self::Element {
        self.elements().nth(index).unwrap()
    }

    /// Mutably borrow the n-th element of a buffer
    #[inline]
    fn element_mut(&mut self, index: usize) -> Self::ElementMut<'_> {
        self.elements_mut().nth(index).unwrap()
    }

    /// "Consume" the buffer (since it's Copy, it can actually still be used),
    /// yielding STREAMS inner elements in the process
    fn elements(&self) -> impl Iterator<Item = Self::Element>;

    /// Mutably borrow the inner elements, yielding references to them
    fn elements_mut(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>>;
}

/// Iterator item types that are supported by IteratorILP
///
/// This can be...
///
/// - A primitive machine type (boolean, integer or float).
/// - A SIMD vector of such a type.
/// - An array-, tuple- and Option-based combination of the above types.
/// - A shared &-reference to any of the above types.
///
/// By restricting itself to such types, IteratorILP can enjoy a much more
/// performant and ergonomic implementation.
pub trait Item: Copy {
    /// Owned version of Self used during processing
    ///
    /// This is basically Self with all inner references recursively replaced
    /// with matching owned value types. See its [`Owned`] type alias for some
    /// examples.
    type Owned: Element + FromItem<Self>;

    /// Convert the current iterator item to an owned version of itself by
    /// turning all shared references into deep copies of the target value.
    fn to_owned(self) -> Self::Owned {
        Self::Owned::from_item(self)
    }

    /// Buffer of STREAMS owned instances of Self
    #[doc(hidden)]
    type Buffer<const STREAMS: usize>: Buffer<STREAMS, Element = Self::Owned>;
}
/*//
// HACK: Disabling this to allow references to be buffered
// References are buffered as owned values
impl<I: Item> Item for &I {
    type Owned = I::Owned;
    type Buffer<const STREAMS: usize> = I::Buffer<STREAMS>;
}*/

/// Owned version of a supported iterator item type, with all shared references
/// replaced by deep copies of the ultimately targeted value.
///
/// To give some examples...
///
/// - `Owned<&f32>` is `f32`
/// - `Owned<[&&u8; N]>` is `[u8; N]`
/// - `Owned<(&i16, f64)>` is `(i16, f64)`
pub type Owned<I> = <I as Item>::Owned;

/// Iterator items that are owned values and can thus be buffered directly
pub trait OwnedItem: Item<Owned = Self> {}
//
impl<I: Item<Owned = I>> OwnedItem for I {}

/// Buffer for a particular item type and number of ILP streams
pub(crate) type BufferOf<I, const STREAMS: usize> = <I as Item>::Buffer<STREAMS>;

// === HACK: Buffering references directly to work around Zip issues ===

impl<'e, E: Element> FromItem<&'e E> for &'e E {
    #[inline]
    fn from_item(item: Self) -> Self {
        item
    }
}

// SAFETY: elements_assume_init() and elements_write() are iterators
//         over arrays of STREAMS elements, so they yield STREAMS things
unsafe impl<'e, E: Element, const STREAMS: usize> MaybeUninitBuffer<STREAMS, [&'e E; STREAMS]>
    for [MaybeUninit<&'e E>; STREAMS]
{
    fn uninit() -> Self {
        core::array::from_fn(|_| MaybeUninit::uninit())
    }

    type ElementAssumeInit<'a>
        = &'a MaybeUninit<&'e E>
    where
        Self: 'a;

    fn elements_assume_init(&self) -> impl Iterator<Item = Self::ElementAssumeInit<'_>> {
        self.iter()
    }

    type ElementWrite<'a>
        = &'a mut MaybeUninit<&'e E>
    where
        Self: 'a;

    fn elements_write(&mut self) -> impl Iterator<Item = Self::ElementWrite<'_>> {
        self.iter_mut()
    }

    unsafe fn assume_init(self) -> [&'e E; STREAMS] {
        // SAFETY: Per function API contract
        self.map(|elem| unsafe { elem.assume_init() })
    }
}

// SAFETY: elements() and elements_mut() methods forward to array
//         methods which trivially follow the expected property.
unsafe impl<'e, E: Element, const STREAMS: usize> Buffer<STREAMS> for [&'e E; STREAMS] {
    type Element = &'e E;

    type ElementMut<'a>
        = &'a mut &'e E
    where
        Self: 'a;

    type MaybeUninit = [MaybeUninit<&'e E>; STREAMS];

    #[inline]
    unsafe fn from_elements_unchecked(mut iter: impl Iterator<Item = &'e E>) -> Self {
        // SAFETY: core::array::from_fn will pull STREAMS elements, and
        //         per function precondition iter is guaranteed to yield
        //         at least STREAMS elements.
        core::array::from_fn(|_| unsafe { iter.next().unwrap_unchecked() })
    }

    #[inline]
    fn elements(&self) -> impl Iterator<Item = &'e E> {
        self.iter().copied()
    }

    #[inline]
    fn elements_mut(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
        self.iter_mut()
    }
}

impl<'e, E: Element> Item for &'e E {
    type Owned = &'e E;
    type Buffer<const STREAMS: usize> = [&'e E; STREAMS];
}

// === Types with native machine support are buffered into contiguous arrays ===
//
// This enables autovectorization and is otherwise generally good for machine
// performance due to spatial locality considerations.

impl<E: Element> ElementAssumeInit for &MaybeUninit<E> {
    type Target = E;

    #[inline]
    unsafe fn assume_init(&self) -> E {
        // SAFETY: Per safety contract
        unsafe { MaybeUninit::assume_init(**self) }
    }
}

impl<E: Element> ElementAssumeInit for &mut MaybeUninit<E> {
    type Target = E;

    #[inline]
    unsafe fn assume_init(&self) -> E {
        // SAFETY: Per safety contract
        unsafe { MaybeUninit::assume_init(**self) }
    }
}

impl<E: Element> ElementAssumeInit for &mut E {
    type Target = E;

    #[inline]
    unsafe fn assume_init(&self) -> E {
        **self
    }
}

impl<E: Element> ElementWrite for &mut MaybeUninit<E> {
    #[inline]
    fn write(&mut self, value: E) {
        MaybeUninit::write(*self, value);
    }
}

impl<E: Element> ElementWrite for &mut E {
    #[inline]
    fn write(&mut self, value: E) {
        **self = value;
    }
}

impl<E: Element> ElementRead for &mut E {
    #[inline]
    fn read(&self) -> E {
        **self
    }
}

macro_rules! buffer_primitives {
    ($($primitive:ty),*) => {$(
        impl FromItem<$primitive> for $primitive {
            #[inline]
            fn from_item(item: Self) -> Self {
                item
            }
        }

        // SAFETY: elements_assume_init() and elements_write() are iterators
        //         over arrays of STREAMS elements, so they yield STREAMS things
        unsafe impl<const STREAMS: usize> MaybeUninitBuffer<STREAMS, [$primitive; STREAMS]>
            for [MaybeUninit<$primitive>; STREAMS]
        {
            fn uninit() -> Self {
                core::array::from_fn(|_| MaybeUninit::uninit())
            }

            type ElementAssumeInit<'a> = &'a MaybeUninit<$primitive> where Self: 'a;

            fn elements_assume_init(&self) -> impl Iterator<Item = Self::ElementAssumeInit<'_>> {
                self.iter()
            }

            type ElementWrite<'a> = &'a mut MaybeUninit<$primitive> where Self: 'a;

            fn elements_write(&mut self) -> impl Iterator<Item = Self::ElementWrite<'_>> {
                self.iter_mut()
            }

            unsafe fn assume_init(self) -> [$primitive; STREAMS] {
                // SAFETY: Per function API contract
                self.map(|elem| unsafe { elem.assume_init() })
            }
        }

        // SAFETY: elements() and elements_mut() methods forward to array
        //         methods which trivially follow the expected property.
        unsafe impl<const STREAMS: usize> Buffer<STREAMS> for [$primitive; STREAMS] {
            type Element = $primitive;

            type ElementMut<'a>
                = &'a mut $primitive
            where
                Self: 'a;

            type MaybeUninit = [MaybeUninit<$primitive>; STREAMS];

            #[inline]
            unsafe fn from_elements_unchecked(mut iter: impl Iterator<Item = $primitive>) -> Self {
                // SAFETY: core::array::from_fn will pull STREAMS elements, and
                //         per function precondition iter is guaranteed to yield
                //         at least STREAMS elements.
                core::array::from_fn(|_| unsafe { iter.next().unwrap_unchecked() })
            }

            #[inline]
            fn elements(&self) -> impl Iterator<Item = $primitive> {
                self.iter().copied()
            }

            #[inline]
            fn elements_mut(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
                self.iter_mut()
            }
        }

        impl Item for $primitive {
            type Owned = $primitive;
            type Buffer<const STREAMS: usize> = [$primitive; STREAMS];
        }
    )*};
}
//
buffer_primitives!(bool, f32, f64, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
//
#[cfg(feature = "safe_arch")]
mod safe_arch {
    use super::*;
    use ::safe_arch::{m128, m128d, m128i, m256, m256d, m256i, m512, m512d, m512i};
    buffer_primitives!(m128, m128d, m128i, m256, m256d, m256i, m512, m512d, m512i);
}
//
#[cfg(feature = "wide")]
mod wide {
    use super::*;
    use ::wide::{
        f32x16, f32x4, f32x8, f64x2, f64x4, f64x8, i16x16, i16x32, i16x8, i32x16, i32x4, i32x8,
        i64x2, i64x4, i64x8, i8x16, i8x32, i8x64, u16x16, u16x32, u16x8, u32x16, u32x4, u32x8,
        u64x2, u64x4, u64x8, u8x16, u8x32, u8x64,
    };
    buffer_primitives!(
        f32x16, f32x4, f32x8, f64x2, f64x4, f64x8, i16x16, i16x32, i16x8, i32x16, i32x4, i32x8,
        i64x2, i64x4, i64x8, i8x16, i8x32, i8x64, u16x16, u16x32, u16x8, u32x16, u32x4, u32x8,
        u64x2, u64x4, u64x8, u8x16, u8x32, u8x64
    );
}

#[cfg(feature = "fearless_simd")]
mod fearless_simd {
    use super::*;
    use ::fearless_simd::{
        f32x16, f32x4, f32x8, f64x2, f64x4, f64x8, i16x16, i16x32, i16x8, i32x16, i32x4, i32x8,
        i64x2, i64x4, i64x8, i8x16, i8x32, i8x64, mask16x16, mask16x32, mask16x8, mask32x16,
        mask32x4, mask32x8, mask64x2, mask64x4, mask64x8, mask8x16, mask8x32, mask8x64, u16x16,
        u16x32, u16x8, u32x16, u32x4, u32x8, u64x2, u64x4, u64x8, u8x16, u8x32, u8x64, Simd,
    };
    macro_rules! buffer_fearless_simd {
        ($($generic:ident),*) => {$(
            impl<S: Simd> Element for $generic<S> {}

            impl<S: Simd> FromItem<$generic<S>> for $generic<S> {
                #[inline]
                fn from_item(item: Self) -> Self {
                    item
                }
            }

            // SAFETY: elements_assume_init() and elements_write() are iterators
            //         over arrays of STREAMS elements, yielding STREAMS things
            unsafe impl<S: Simd, const STREAMS: usize> MaybeUninitBuffer<STREAMS, [$generic<S>; STREAMS]>
                for [MaybeUninit<$generic<S>>; STREAMS]
            {
                fn uninit() -> Self {
                    core::array::from_fn(|_| MaybeUninit::uninit())
                }

                type ElementAssumeInit<'a> = &'a MaybeUninit<$generic<S>> where Self: 'a;

                fn elements_assume_init(&self) -> impl Iterator<Item = Self::ElementAssumeInit<'_>> {
                    self.iter()
                }

                type ElementWrite<'a> = &'a mut MaybeUninit<$generic<S>> where Self: 'a;

                fn elements_write(&mut self) -> impl Iterator<Item = Self::ElementWrite<'_>> {
                    self.iter_mut()
                }

                unsafe fn assume_init(self) -> [$generic<S>; STREAMS] {
                    // SAFETY: Per function API contract
                    self.map(|elem| unsafe { elem.assume_init() })
                }
            }

            // SAFETY: elements() and elements_mut() methods forward to array
            //         methods which trivially follow the expected property.
            unsafe impl<const STREAMS: usize, S: Simd> Buffer<STREAMS> for [$generic<S>; STREAMS]
            {
                type Element = $generic<S>;

                type ElementMut<'a>
                    = &'a mut Self::Element
                where
                    Self: 'a;

                type MaybeUninit = [MaybeUninit<$generic<S>>; STREAMS];

                #[inline]
                unsafe fn from_elements_unchecked(mut iter: impl Iterator<Item = Self::Element>) -> Self {
                    // SAFETY: core::array::from_fn will pull STREAMS elements, and
                    //         per function precondition iter is guaranteed to yield
                    //         at least STREAMS elements.
                    core::array::from_fn(|_| unsafe { iter.next().unwrap_unchecked() })
                }

                #[inline]
                fn elements(&self) -> impl Iterator<Item = Self::Element> {
                    self.iter().copied()
                }

                #[inline]
                fn elements_mut(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
                    self.iter_mut()
                }
            }

            impl<S: Simd> Item for $generic<S> {
                type Owned = Self;
                type Buffer<const STREAMS: usize> = [Self; STREAMS];
            }
        )*};
    }
    buffer_fearless_simd!(
        f32x16, f32x4, f32x8, f64x2, f64x4, f64x8, i16x16, i16x32, i16x8, i32x16, i32x4, i32x8,
        i64x2, i64x4, i64x8, i8x16, i8x32, i8x64, mask16x16, mask16x32, mask16x8, mask32x16,
        mask32x4, mask32x8, mask64x2, mask64x4, mask64x8, mask8x16, mask8x32, mask8x64, u16x16,
        u16x32, u16x8, u32x16, u32x4, u32x8, u64x2, u64x4, u64x8, u8x16, u8x32, u8x64
    );
}

// TODO: Add remaining SIMD types: pulp, macerator, std::simd

/*// === Arrays of supported types are bufferred into an array of buffers ===
//
// This SoA layout is embraced for consistency with tuples, athough it is
// expected to be less often worthwhile than for tuples.

impl<I: Item, E: Element + FromItem<I>, const N: usize> FromItem<[I; N]> for [E; N] {
    #[inline]
    fn from_item(item: [I; N]) -> [E; N] {
        item.map(<E as FromItem<I>>::from_item)
    }
}

impl<EA: ElementAssumeInit, const N: usize> ElementAssumeInit for [EA; N] {
    type Target = [EA::Target; N];

    #[inline]
    unsafe fn assume_init(&self) -> Self::Target {
        let mut iter = self.iter();
        // SAFETY: Per safety contract
        core::array::from_fn(|_| unsafe { iter.next().unwrap().assume_init() })
    }
}

impl<EW: ElementWrite, const N: usize> ElementWrite for [EW; N] {
    #[inline]
    fn write(&mut self, value: Self::Target) {
        for (target, value) in self.iter_mut().zip(value) {
            target.write(value);
        }
    }
}

impl<ER: ElementRead, const N: usize> ElementRead for [ER; N] {
    #[inline]
    fn read(&self) -> Self::Target {
        let mut iter = self.iter();
        std::array::from_fn(|_| iter.next().unwrap().read())
    }
}

// SAFETY: - elements_trusted is constructed from a mapped range of STREAMS
//           elements, and is thus guaranteed to yield STREAMS items.
//         - Through zipping, it iterates over everything
unsafe impl<const STREAMS: usize, B: Buffer<STREAMS>, const N: usize>
    MaybeUninitBuffer<STREAMS, [B; N]> for [B::MaybeUninit; N]
{
    fn uninit() -> Self {
        core::array::from_fn(|_| MaybeUninitBuffer::uninit())
    }

    type ElementAssumeInit<'a>
        = [ElementAssumeInitOf<'a, STREAMS, B>; N]
    where
        Self: 'a;

    fn elements_assume_init(&self) -> impl Iterator<Item = Self::ElementAssumeInit<'_>> {
        let mut iters = self.each_ref().map(|buffer| buffer.elements_assume_init());
        (0..STREAMS).map(move |_| std::array::from_fn(|elem_idx| iters[elem_idx].next().unwrap()))
    }

    type ElementWrite<'a>
        = [ElementWriteOf<'a, STREAMS, B>; N]
    where
        Self: 'a;

    fn elements_write(&mut self) -> impl Iterator<Item = Self::ElementWrite<'_>> {
        let mut iters = self.each_mut().map(|buffer| buffer.elements_write());
        (0..STREAMS).map(move |_| std::array::from_fn(|elem_idx| iters[elem_idx].next().unwrap()))
    }

    unsafe fn assume_init(self) -> [B; N] {
        // SAFETY: Per function API contract
        self.map(|elem| unsafe { elem.assume_init() })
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

    type MaybeUninit = [B::MaybeUninit; N];

    #[inline]
    fn elements(&self) -> impl Iterator<Item = Self::Element> {
        let mut iters = self.each_ref().map(|buffer| buffer.elements());
        (0..STREAMS).map(move |_| std::array::from_fn(|elem_idx| iters[elem_idx].next().unwrap()))
    }

    #[inline]
    fn elements_mut(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
        let mut iters = self.each_mut().map(|buffer| buffer.elements_mut());
        (0..STREAMS).map(move |_| std::array::from_fn(|elem_idx| iters[elem_idx].next().unwrap()))
    }
}

impl<I: Item, const N: usize> Item for [I; N] {
    type Owned = [I::Owned; N];
    type Buffer<const STREAMS: usize> = [I::Buffer<STREAMS>; N];
}*/

// === Tuples of supported types are bufferred into a tuple of buffers ===
//
// This is needed to achieve good performance from zipped iterators, which most
// often originate from a zip of iterators over individual arrays.

// Tuples work in an SoA layout, just like arrays
macro_rules! buffer_tuples {
    ($(
        ($($t:ident.$u:ident),*),
    )*) => {$(
        impl<$($t: Item, $u: FromItem<$t>),*> FromItem<($($t,)*)> for ($($u,)*) {
            #[expect(non_snake_case)]
            #[inline]
            fn from_item(($($t,)*): ($($t,)*)) -> ($($u,)*) {
                ($(<$u as FromItem<$t>>::from_item($t),)*)
            }
        }

        impl<$($t: ElementAssumeInit),*> ElementAssumeInit for ($($t,)*) {
            type Target = ($($t::Target,)*);

            #[expect(non_snake_case)]
            #[inline]
            unsafe fn assume_init(&self) -> Self::Target {
                let ($($t,)*) = self;
                // SAFETY: Per safety contract
                unsafe { ($($t.assume_init(),)*) }
            }
        }

        impl<$($t: ElementWrite),*> ElementWrite for ($($t,)*) {
            #[expect(non_snake_case)]
            #[inline]
            fn write(&mut self, ($($u,)*): Self::Target) {
                let ($($t,)*) = self;
                $(
                    $t.write($u);
                )*
            }
        }

        impl<$($t: ElementRead),*> ElementRead for ($($t,)*) {
            #[expect(non_snake_case)]
            #[inline]
            fn read(&self) -> Self::Target {
                let ($($t,)*) = self;
                ($($t.read(),)*)
            }
        }

        // SAFETY: - elements_trusted is constructed from a mapped range of STREAMS
        //           elements, and is thus guaranteed to yield STREAMS items.
        //         - Through zipping, it iterates of everything
        unsafe impl<const STREAMS: usize, $($u: Buffer<STREAMS>),*>
            MaybeUninitBuffer<STREAMS, ($($u,)*)> for ($($u::MaybeUninit,)*)
        {
            fn uninit() -> Self {
                ($($u::MaybeUninit::uninit(),)*)
            }

            type ElementAssumeInit<'a> = (
                $(ElementAssumeInitOf<'a, STREAMS, $u>,)*
            ) where Self: 'a;

            #[expect(non_snake_case)]
            #[inline]
            fn elements_assume_init(
                &self,
            ) -> impl Iterator<Item = Self::ElementAssumeInit<'_>> {
                let ($($t,)*) = self;
                let ($(mut $t,)*) = ($($t.elements_assume_init(),)*);
                (0..STREAMS).map(move |_| {
                    ($($t.next().unwrap(),)*)
                })
            }

            type ElementWrite<'a> = (
                $(ElementWriteOf<'a, STREAMS, $u>,)*
            ) where Self: 'a;

            #[expect(non_snake_case)]
            #[inline]
            fn elements_write(
                &mut self,
            ) -> impl Iterator<Item = Self::ElementWrite<'_>> {
                let ($($t,)*) = self;
                let ($(mut $t,)*) = ($($t.elements_write(),)*);
                (0..STREAMS).map(move |_| {
                    ($($t.next().unwrap(),)*)
                })
            }

            #[expect(non_snake_case)]
            #[inline]
            unsafe fn assume_init(self) -> ($($u,)*) {
                let ($($t,)*) = self;
                // SAFETY: Per function API contract
                unsafe { ($($t.assume_init(),)*) }
            }
        }

        // SAFETY: Both _trusted() methods start from an explicit range of
        //         length STREAMS, which is passed to map() which doesn't change
        //         its length.
        unsafe impl<const STREAMS: usize, $($u: Buffer<STREAMS>),*> Buffer<STREAMS> for ($($u,)*) {
            type Element = ($($u::Element,)*);

            type ElementMut<'a> = ($($u::ElementMut<'a>,)*) where Self: 'a;

            type MaybeUninit = ($($u::MaybeUninit,)*);

            #[expect(non_snake_case)]
            #[inline]
            fn elements(&self) -> impl Iterator<Item = Self::Element> {
                let ($($t,)*) = self;
                let ($(mut $t,)*) = ($($t.elements(),)*);
                (0..STREAMS).map(move |_| {
                    ($($t.next().unwrap(),)*)
                })
            }

            #[expect(non_snake_case)]
            #[inline]
            fn elements_mut(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
                let ($($t,)*) = self;
                let ($(mut $t,)*) = ($($t.elements_mut(),)*);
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
buffer_tuples!(
    (T1.U1),
    (T1.U1, T2.U2),
    (T1.U1, T2.U2, T3.U3),
    (T1.U1, T2.U2, T3.U3, T4.U4),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8, T9.U9),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8, T9.U9, T10.U10),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8, T9.U9, T10.U10, T11.U11),
    (T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8, T9.U9, T10.U10, T11.U11, T12.U12),
    (
        T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8, T9.U9, T10.U10, T11.U11, T12.U12,
        T13.U13
    ),
    (
        T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8, T9.U9, T10.U10, T11.U11, T12.U12,
        T13.U13, T14.U14
    ),
    (
        T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8, T9.U9, T10.U10, T11.U11, T12.U12,
        T13.U13, T14.U14, T15.U15
    ),
    (
        T1.U1, T2.U2, T3.U3, T4.U4, T5.U5, T6.U6, T7.U7, T8.U8, T9.U9, T10.U10, T11.U11, T12.U12,
        T13.U13, T14.U14, T15.U15, T16.U16
    ),
);

// === Options are buffered as arrays of discriminants and values ===

impl<I: Item, E: FromItem<I>> FromItem<Option<I>> for Option<E> {
    #[inline]
    fn from_item(item: Option<I>) -> Option<E> {
        item.map(FromItem::from_item)
    }
}

#[doc(hidden)]
pub struct OptionRead<'a, EA: ElementAssumeInit> {
    present: &'a bool,
    value: EA,
}

impl<'a, EA: ElementAssumeInit> ElementAssumeInit for OptionRead<'a, EA> {
    type Target = Option<EA::Target>;

    #[inline]
    unsafe fn assume_init(&self) -> Self::Target {
        self.read()
    }
}

impl<'a, EA: ElementAssumeInit> ElementRead for OptionRead<'a, EA> {
    #[inline]
    fn read(&self) -> Self::Target {
        // SAFETY: Value is always set when present is set
        self.present.then(|| unsafe { self.value.assume_init() })
    }
}

#[doc(hidden)]
pub struct OptionWrite<'a, EW: ElementWrite> {
    present: &'a mut bool,
    value: EW,
}

impl<'a, EW: ElementWrite> ElementAssumeInit for OptionWrite<'a, EW> {
    type Target = Option<EW::Target>;

    #[inline]
    unsafe fn assume_init(&self) -> Self::Target {
        self.read()
    }
}

impl<'a, EW: ElementWrite> ElementRead for OptionWrite<'a, EW> {
    #[inline]
    fn read(&self) -> Self::Target {
        // SAFETY: Value is always set when present is set
        self.present.then(|| unsafe { self.value.assume_init() })
    }
}

impl<'a, EW: ElementWrite> ElementWrite for OptionWrite<'a, EW> {
    #[inline]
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
#[doc(hidden)]
pub struct OptionBuffer<const STREAMS: usize, B: Buffer<STREAMS>> {
    presence: [bool; STREAMS],
    values: B::MaybeUninit,
}

// SAFETY: - elements_trusted is constructed from a mapped range of STREAMS
//           elements, and is thus guaranteed to yield STREAMS items.
//         - Through zipping, it iterates over everything
unsafe impl<const STREAMS: usize, B: Buffer<STREAMS>>
    MaybeUninitBuffer<STREAMS, OptionBuffer<STREAMS, B>> for OptionBuffer<STREAMS, B>
{
    fn uninit() -> Self {
        Self {
            presence: [false; STREAMS],
            values: B::MaybeUninit::uninit(),
        }
    }

    type ElementAssumeInit<'a>
        = OptionRead<'a, ElementAssumeInitOf<'a, STREAMS, B>>
    where
        Self: 'a;

    fn elements_assume_init(&self) -> impl Iterator<Item = Self::ElementAssumeInit<'_>> {
        (self.presence.iter().zip(self.values.elements_assume_init()))
            .map(|(present, value)| OptionRead { present, value })
    }

    type ElementWrite<'a>
        = OptionWrite<'a, ElementWriteOf<'a, STREAMS, B>>
    where
        Self: 'a;

    fn elements_write(&mut self) -> impl Iterator<Item = Self::ElementWrite<'_>> {
        (self.presence.iter_mut().zip(self.values.elements_write()))
            .map(|(present, value)| OptionWrite { present, value })
    }

    unsafe fn assume_init(self) -> OptionBuffer<STREAMS, B> {
        self
    }
}

// SAFETY: Both trusted methods start from a zip of iterators over arrays and
//         buffers of length STREAMS, which are both trusted to have length
//         STREAMS, and only apply homogeneous zips and maps which don't change
//         this length.
unsafe impl<const STREAMS: usize, B: Buffer<STREAMS>> Buffer<STREAMS> for OptionBuffer<STREAMS, B> {
    type Element = Option<B::Element>;

    type ElementMut<'a>
        = ElementWriteOf<'a, STREAMS, Self>
    where
        Self: 'a;

    type MaybeUninit = Self;

    #[inline]
    fn elements(&self) -> impl Iterator<Item = Self::Element> {
        self.elements_assume_init().map(|element| element.read())
    }

    #[inline]
    fn elements_mut(&mut self) -> impl Iterator<Item = Self::ElementMut<'_>> {
        self.elements_write()
    }
}

impl<I: Item> Item for Option<I> {
    type Owned = Option<I::Owned>;
    type Buffer<const STREAMS: usize> = OptionBuffer<STREAMS, I::Buffer<STREAMS>>;
}

// ---

// TODO: Add more tests after modularizing
/*type X = <((&'static &'static f32, f32), [Option<&'static f32>; 3]) as Item>::Buffer<4>;
const fn test(_: X) {}
const _: () = const {
    test((
        ([0.0; 4], [0.0; 4]),
        [OptionBuffer {
            presence: [false; 4],
            values: [MaybeUninit::uninit(); 4],
        }; 3],
    ))
};*/
type X = <((&'static &'static f32, f32), Option<&'static f32>) as Item>::Buffer<4>;
const fn test(_: X) {}
const _: () = const {
    test((
        ([&&0.0; 4], [0.0; 4]),
        OptionBuffer {
            presence: [false; 4],
            values: [MaybeUninit::uninit(); 4],
        },
    ))
};
