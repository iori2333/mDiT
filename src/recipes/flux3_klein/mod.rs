pub mod i2i;
pub mod t2i;

use super::RecipeRegistry;

/// Register all recipes in the `flux3_klein` family (`flux3_klein/t2i`, `flux3_klein/i2i`).
pub fn register(registry: &mut RecipeRegistry) {
    registry.register(Box::new(t2i::Flux3KleinT2IRegistered));
    registry.register(Box::new(i2i::Flux3KleinI2IRegistered));
}
