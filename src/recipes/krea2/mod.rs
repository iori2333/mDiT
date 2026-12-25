pub mod t2i;

use super::RecipeRegistry;

/// Register all recipes in the `krea2` family (e.g. `krea2/t2i`, future `krea2/i2i`, ...).
pub fn register(registry: &mut RecipeRegistry) {
    registry.register(Box::new(t2i::Krea2T2IRegistered));
}
