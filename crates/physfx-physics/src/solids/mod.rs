//! Solids and mechanical contact physical synthesis modules.
//!
//! Phase 1 implements [`ModalBank`] (with canonical material tables via [`material_presets`])
//! and [`ContactExciter`].
//! Phase 2 adds [`CoupledFrictionModal`].

mod contact_exciter;
mod coupled_friction_modal;
mod materials;
mod modal_bank;

pub use contact_exciter::{
    CONTACT_EXCITER_DESCRIPTOR, CONTACT_EXCITER_PARAMS, ContactExciter, ContactExciterConfig,
    ContactExciterParams, ExciterMode, hertz_contact_duration_s,
};
pub use coupled_friction_modal::{
    COUPLED_FRICTION_MODAL_DESCRIPTOR, COUPLED_FRICTION_MODAL_PARAMS, CoupledFrictionModal,
    CoupledFrictionModalConfig, CoupledFrictionModalParams, MAX_COUPLED_MODES,
};
pub use materials::{MaterialKind, MaterialPreset, ModeSpec, material_preset, material_presets};
pub use modal_bank::{
    MAX_MODAL_MODES, MODAL_BANK_DESCRIPTOR, MODAL_BANK_PARAMS, ModalBank, ModalBankConfig,
    ModalBankParams,
};
