/*
Open Asset Import Library (assimp)
----------------------------------------------------------------------

Copyright (c) 2006-2025, assimp team

All rights reserved.

Redistribution and use of this software in source and binary forms,
with or without modification, are permitted provided that the
following conditions are met:

* Redistributions of source code must retain the above
  copyright notice, this list of conditions and the
  following disclaimer.

* Redistributions in binary form must reproduce the above
  copyright notice, this list of conditions and the
  following disclaimer in the documentation and/or other
  materials provided with the distribution.

* Neither the name of the assimp team, nor the names of its
  contributors may be used to endorse or promote products
  derived from this software without specific prior
  written permission of the assimp team.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

----------------------------------------------------------------------
*/

/** @file NPYExporter.h
 * Declares the exporter class to write a scene's node hierarchy as a pickled
 * poselib SkeletonState .npy file.
 */
#pragma once
#ifndef AI_NPYEXPORTER_H_INC
#define AI_NPYEXPORTER_H_INC

#include <cstdint>
#include <string>
#include <vector>

struct aiScene;
struct aiNode;

namespace Assimp {

class ExportProperties;

// ------------------------------------------------------------------------------------------------
/** Helper class to export a given scene to a NPY file.
 *
 *  The output mirrors what python's
 *  numpy.save(filename, np.array(skeleton_state_ordered_dict, dtype=object), allow_pickle=True)
 *  produces for a poselib SkeletonState. Every node in the scene hierarchy becomes a joint
 *  (depth-first, parents before children) and the node transformations are written as the
 *  local rest pose (is_local = True). Scale is discarded. */
// ------------------------------------------------------------------------------------------------
class NPYExporter {
public:
    /// Constructor for a specific scene to export
    NPYExporter(const char *filename, const aiScene *pScene, const ExportProperties *pProperties);

    /// Binary output (npy header + pickle stream)
    std::vector<uint8_t> mOutput;

private:
    /// Flatten the node hierarchy into joint arrays
    void CollectJoints(const aiNode *node, int32_t parentIndex);

    /// Serialize the joint arrays into mOutput
    void WriteFile();

private:
    const std::string mFilename;
    const aiScene *mScene;

    std::vector<std::string> mNames;
    std::vector<int64_t> mParentIndices;
    std::vector<float> mRotations;    // [n, 4] x, y, z, w
    std::vector<float> mTranslations; // [n, 3]
};

} // namespace Assimp

#endif // AI_NPYEXPORTER_H_INC
