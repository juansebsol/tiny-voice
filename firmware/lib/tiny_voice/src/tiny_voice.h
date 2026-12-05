// tiny-voice: offline voice recognition with a user-expandable vocabulary.
//
//   audio (16 kHz int16) --logMelU8--> features --embed--> 64-d embedding --Vocabulary::match--> Decision
//
// Portable C++ (no Arduino dependency): the same files compile for the ESP32 and for
// the host test that checks them against the TypeScript reference (firmware/test).
// Build with -ffp-contract=off.
#pragma once

#include "tv_encoder.h"
#include "tv_frontend.h"
#include "tv_matcher.h"
#include "tv_model_data.h"
#include "tv_vocabulary.h"
