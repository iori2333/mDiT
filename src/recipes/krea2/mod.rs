#[cfg(feature = "recipe-krea2-t2i")]
pub mod t2i;

use super::RecipeRegistry;

/// Register all compiled recipes in the `krea2` family (e.g. `krea2/t2i`, future `krea2/i2i`, ...).
pub fn register(_registry: &mut RecipeRegistry) {
    #[cfg(feature = "recipe-krea2-t2i")]
    _registry.register(Box::new(t2i::Krea2T2IRegistered));
}
