pub mod i2i;
pub mod t2i;

use super::RecipeRegistry;

/// Register all recipes in the `krea2` family (`krea2/t2i`, `krea2/i2i`).
pub fn register(registry: &mut RecipeRegistry) {
    registry.register(Box::new(t2i::Krea2T2IRegistered));
    registry.register(Box::new(i2i::Krea2I2IRegistered));
}
