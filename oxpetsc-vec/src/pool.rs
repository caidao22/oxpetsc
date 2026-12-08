//! Reusable buffers for temporaries, so that solver iterations do not allocate.

use crate::{Layout, MemSpace};
use oxpetsc_core::{CommData, Result, bail};
use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};

/// Free buffers, each a boxed `Vec<T>`, by element type and length.
type FreeLists = HashMap<(TypeId, usize), Vec<Box<dyn Any + Send>>>;

/// Free buffers by element type and length. Each layout has one, in the layout's memory space.
#[derive(Default)]
pub(crate) struct Pool {
    free: Mutex<FreeLists>,
}

impl fmt::Debug for Pool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let free = self
            .free
            .lock()
            .map_or(0, |m| m.values().map(Vec::len).sum());
        write!(f, "Pool {{ free buffers: {free} }}")
    }
}

impl Pool {
    fn take<T: CommData>(&self, len: usize) -> Vec<T> {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        free.get_mut(&(TypeId::of::<T>(), len))
            .and_then(Vec::pop)
            .and_then(|b| b.downcast::<Vec<T>>().ok())
            .map_or_else(|| vec![T::default(); len], |b| *b)
    }

    fn give<T: CommData>(&self, data: Vec<T>) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        free.entry((TypeId::of::<T>(), data.len()))
            .or_default()
            .push(Box::new(data));
    }
}

/// A buffer for temporaries from [`Layout::buffer`], in the layout's memory space. It returns to
/// the layout's pool when dropped, so a solver that needs the same buffer in every iteration
/// allocates it once.
pub struct Buffer<T: CommData> {
    data: Vec<T>,
    space: MemSpace,
    pool: Arc<Pool>,
}

impl<T: CommData> fmt::Debug for Buffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Buffer {{ len: {}, space: {:?} }}",
            self.data.len(),
            self.space
        )
    }
}

impl<T: CommData> Buffer<T> {
    /// The number of values.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the buffer holds no values.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The values, for a kernel that runs on the CPU.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the memory space has no CPU kernels.
    pub fn cpu(&self) -> Result<&[T]> {
        match self.space {
            MemSpace::Host | MemSpace::Separate => Ok(&self.data),
            #[allow(unreachable_patterns)]
            space => bail!(Unsupported, "no CPU kernel for {space:?} memory"),
        }
    }

    /// The values for writing by a kernel that runs on the CPU.
    ///
    /// # Errors
    ///
    /// `Unsupported` if the memory space has no CPU kernels.
    pub fn cpu_mut(&mut self) -> Result<&mut [T]> {
        match self.space {
            MemSpace::Host | MemSpace::Separate => Ok(&mut self.data),
            #[allow(unreachable_patterns)]
            space => bail!(Unsupported, "no CPU kernel for {space:?} memory"),
        }
    }
}

impl<T: CommData> Drop for Buffer<T> {
    fn drop(&mut self) {
        self.pool.give(std::mem::take(&mut self.data));
    }
}

impl Layout {
    /// A buffer of `len` values in the layout's memory space, for temporaries such as ghost
    /// values. Its values are unspecified: zero when new, otherwise left from earlier use. It
    /// returns to the layout's pool when dropped, and a later call for the same type and length
    /// reuses it.
    ///
    /// # Examples
    ///
    /// ```
    /// use oxpetsc_core::Comm;
    /// use oxpetsc_vec::Layout;
    ///
    /// # fn main() -> oxpetsc_core::Result<()> {
    /// let layout = Layout::from_global(&Comm::serial(), 10)?;
    /// let mut b = layout.buffer::<f64>(3);
    /// b.cpu_mut()?.copy_from_slice(&[1.0, 2.0, 3.0]);
    /// assert_eq!(b.cpu()?.iter().sum::<f64>(), 6.0);
    /// # Ok(())
    /// # }
    /// ```
    pub fn buffer<T: CommData>(&self, len: usize) -> Buffer<T> {
        Buffer {
            data: self.pool.take(len),
            space: self.space(),
            pool: self.pool.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxpetsc_core::Comm;

    #[test]
    fn buffers_are_reused_by_type_and_length() -> Result<()> {
        let layout = Layout::from_global(&Comm::serial(), 4)?;
        let first = layout.buffer::<f64>(5);
        let at = first.cpu()?.as_ptr();
        drop(first);
        // The same type and length get the same memory, others new memory.
        let again = layout.buffer::<f64>(5);
        assert_eq!(again.cpu()?.as_ptr(), at);
        let other = layout.buffer::<f64>(5);
        assert_ne!(other.cpu()?.as_ptr(), at);
        let single = layout.buffer::<f32>(5);
        assert_eq!(single.len(), 5);
        assert_eq!(format!("{layout:?}").matches("free buffers: 0").count(), 1);
        drop((again, other, single));
        assert!(format!("{layout:?}").contains("free buffers: 3"));
        Ok(())
    }
}
