#[cfg(feature = "recipe-flux3-klein-t2i")]
pub mod t2i;

use super::RecipeRegistry;

pub fn register(_registry: &mut RecipeRegistry) {
    #[cfg(feature = "recipe-flux3-klein-t2i")]
    _registry.register(Box::new(t2i::Flux3KleinT2IRegistered));
}
