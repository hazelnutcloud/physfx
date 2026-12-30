//! Solids and mechanical contact physical synthesis modules.
//!
//! Phase 1 implements [`ModalBank`] (with canonical material tables via [`material_presets`])
//! and [`ContactExciter`].

mod contact_exciter;
mod materials;
mod modal_bank;

pub use contact_exciter::{
    CONTACT_EXCITER_DESCRIPTOR, CONTACT_EXCITER_PARAMS, ContactExciter, ContactExciterConfig,
    ContactExciterParams, ExciterMode, hertz_contact_duration_s,
};
pub use materials::{MaterialKind, MaterialPreset, ModeSpec, material_preset, material_presets};
pub use modal_bank::{
    MAX_MODAL_MODES, MODAL_BANK_DESCRIPTOR, MODAL_BANK_PARAMS, ModalBank, ModalBankConfig,
    ModalBankParams,
};
