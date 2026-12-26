pub mod i2i;
pub mod t2i;

use crate::recipes::RecipeRegistry;

pub fn register(registry: &mut RecipeRegistry) {
    registry.register(Box::new(t2i::MossImageT2IRegistered));
    registry.register(Box::new(i2i::MossImageI2IRegistered));
}
