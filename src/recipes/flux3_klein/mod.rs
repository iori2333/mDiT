pub mod t2i;

use super::RecipeRegistry;

pub fn register(registry: &mut RecipeRegistry) {
    registry.register(Box::new(t2i::Flux3KleinT2IRegistered));
}
