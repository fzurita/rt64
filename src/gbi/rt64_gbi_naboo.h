//
// RT64
//

#pragma once

#include "rt64_gbi.h"

namespace RT64 {
    namespace GBI_F5NABOO {
        void setup(GBI *gbi);
        void beginTask(State *state, uint32_t startPhys, DisplayList **dl);
        bool checkChunkBoundary(State *state, DisplayList **dl);
    };
};
