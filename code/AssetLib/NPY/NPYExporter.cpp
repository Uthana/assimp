/*
Open Asset Import Library (assimp)
----------------------------------------------------------------------

Copyright (c) 2006-2025, assimp team

All rights reserved.

Redistribution and use of this software in source and binary forms,
with or without modification, are permitted provided that the following
conditions are met:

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

#if !defined(ASSIMP_BUILD_NO_EXPORT) && !defined(ASSIMP_BUILD_NO_NPY_EXPORTER)

#include "NPYExporter.h"
#include <assimp/Exceptional.h>
#include <assimp/IOSystem.hpp>
#include <assimp/Exporter.hpp>
#include <assimp/scene.h>
#include <memory>

using namespace Assimp;

namespace Assimp {

// ------------------------------------------------------------------------------------------------
// Worker function for exporting a scene to NPY. Prototyped and registered in Exporter.cpp
void ExportSceneNPY(const char *pFile, IOSystem *pIOSystem, const aiScene *pScene, const ExportProperties *pProperties) {
    // invoke the exporter
    NPYExporter exporter(pFile, pScene, pProperties);

    // Binary mode is critical for pickle data on Windows.
    std::unique_ptr<IOStream> outfile(pIOSystem->Open(pFile, "wb"));
    if (outfile == nullptr) {
        throw DeadlyExportError("could not open output .npy file: " + std::string(pFile));
    }

    if (outfile->Write(exporter.mOutput.data(), exporter.mOutput.size(), 1) != 1) {
        throw DeadlyExportError("short write to .npy file: " + std::string(pFile));
    }
}

} // namespace Assimp

namespace {

// Minimal pickle emitter (protocol 3 opcodes only, no memoization) sufficient to mirror
// numpy.save(filename, np.array(skeleton_state_ordered_dict, dtype=object), allow_pickle=True).
// Raw array data is written in host byte order and tagged little-endian ('<').
struct PickleWriter {
    std::vector<uint8_t> out;

    void Byte(uint8_t b) { out.push_back(b); }
    void U32(uint32_t v) {
        for (int i = 0; i < 4; i++) {
            Byte(static_cast<uint8_t>((v >> (i * 8)) & 0xff));
        }
    }
    void Raw(const void *p, size_t n) {
        const uint8_t *bytes = static_cast<const uint8_t *>(p);
        out.insert(out.end(), bytes, bytes + n);
    }

    void Proto() { Byte(0x80); Byte(3); }
    void Stop() { Byte('.'); }
    void Mark() { Byte('('); }
    void Tuple() { Byte('t'); } // from mark
    void Tuple1() { Byte(0x85); }
    void Tuple3() { Byte(0x87); }
    void EmptyTuple() { Byte(')'); }
    void EmptyList() { Byte(']'); }
    void Append() { Byte('a'); }
    void Appends() { Byte('e'); } // from mark
    void EmptyDict() { Byte('}'); }
    void SetItems() { Byte('u'); } // from mark
    void Reduce() { Byte('R'); }
    void Build() { Byte('b'); }
    void None() { Byte('N'); }
    void Bool(bool b) { Byte(b ? 0x88 : 0x89); } // NEWTRUE / NEWFALSE
    void Int(int32_t v) {
        if (v >= 0 && v < 256) {
            Byte('K'); // BININT1
            Byte(static_cast<uint8_t>(v));
        } else {
            Byte('J'); // BININT
            U32(static_cast<uint32_t>(v));
        }
    }
    void String(const std::string &s) {
        Byte('X'); // BINUNICODE
        U32(static_cast<uint32_t>(s.size()));
        Raw(s.data(), s.size());
    }
    void Bytes(const void *p, size_t n) {
        if (n < 256) {
            Byte('C'); // SHORT_BINBYTES
            Byte(static_cast<uint8_t>(n));
        } else {
            Byte('B'); // BINBYTES
            U32(static_cast<uint32_t>(n));
        }
        Raw(p, n);
    }
    void Global(const std::string &module, const std::string &name) {
        Byte('c'); // GLOBAL
        Raw(module.data(), module.size());
        Byte('\n');
        Raw(name.data(), name.size());
        Byte('\n');
    }

    // numpy.dtype(code) followed by its __setstate__ tuple.
    void Dtype(const std::string &code, const std::string &byteorder, int flags) {
        Global("numpy", "dtype");
        String(code);
        Bool(false);
        Bool(true);
        Tuple3();
        Reduce();
        Mark();
        Int(3);
        String(byteorder);
        None();
        None();
        None();
        Int(-1);
        Int(-1);
        Int(flags);
        Tuple();
        Build();
    }

    // Emits numpy.ndarray via _reconstruct, then BUILD with (version, shape, dtype, fortran, data).
    // Caller emits the data object (bytes or list) between BeginNdArray and EndNdArray.
    void BeginNdArray(const std::vector<int32_t> &shape, const std::string &dtype_code,
            const std::string &byteorder, int dtype_flags) {
        // numpy.core.multiarray._reconstruct loads on both numpy 1.x and 2.x
        // (2.x keeps this path explicitly for old pickles).
        Global("numpy.core.multiarray", "_reconstruct");
        Global("numpy", "ndarray");
        Int(0);
        Tuple1();
        Bytes("b", 1);
        Tuple3();
        Reduce();
        Mark();
        Int(1); // version
        if (shape.empty()) {
            EmptyTuple();
        } else {
            Mark();
            for (int32_t dim : shape) {
                Int(dim);
            }
            Tuple();
        }
        Dtype(dtype_code, byteorder, dtype_flags);
        Bool(false); // fortran_order
    }
    void EndNdArray() {
        Tuple();
        Build();
    }

    // {'arr': ndarray, 'context': {'dtype': context_dtype}}
    void TensorDict(const std::vector<int32_t> &shape, const std::string &dtype_code,
            const std::string &context_dtype, const void *data, size_t size) {
        EmptyDict();
        Mark();
        String("arr");
        BeginNdArray(shape, dtype_code, "<", 0);
        Bytes(data, size);
        EndNdArray();
        String("context");
        EmptyDict();
        Mark();
        String("dtype");
        String(context_dtype);
        SetItems();
        SetItems();
    }

    void BeginOrderedDict() {
        Global("collections", "OrderedDict");
        EmptyTuple();
        Reduce();
        Mark();
    }
    void EndOrderedDict() { SetItems(); }
};

} // anonymous namespace

// ------------------------------------------------------------------------------------------------
NPYExporter::NPYExporter(const char *filename, const aiScene *pScene, const ExportProperties * /*pProperties*/)
    : mFilename(filename), mScene(pScene) {
    if (!mScene || !mScene->mRootNode) {
        throw DeadlyExportError("NPY export: scene has no root node");
    }

    CollectJoints(mScene->mRootNode, -1);
    WriteFile();
}

// ------------------------------------------------------------------------------------------------
void NPYExporter::CollectJoints(const aiNode *node, int32_t parentIndex) {
    const int32_t index = static_cast<int32_t>(mNames.size());

    aiVector3D scale, pos;
    aiQuaternion rot;
    node->mTransformation.Decompose(scale, rot, pos);
    rot.Normalize();

    mNames.emplace_back(node->mName.C_Str());
    mParentIndices.push_back(parentIndex);
    mRotations.push_back(static_cast<float>(rot.x));
    mRotations.push_back(static_cast<float>(rot.y));
    mRotations.push_back(static_cast<float>(rot.z));
    mRotations.push_back(static_cast<float>(rot.w));
    mTranslations.push_back(static_cast<float>(pos.x));
    mTranslations.push_back(static_cast<float>(pos.y));
    mTranslations.push_back(static_cast<float>(pos.z));

    for (unsigned int i = 0; i < node->mNumChildren; ++i) {
        CollectJoints(node->mChildren[i], index);
    }
}

// ------------------------------------------------------------------------------------------------
void NPYExporter::WriteFile() {
    const int32_t n = static_cast<int32_t>(mNames.size());
    const float rootTranslation[3] = { mTranslations[0], mTranslations[1], mTranslations[2] };

    PickleWriter w;
    w.Proto();

    // 0-d object ndarray wrapping the OrderedDict (what numpy.save does for a pickled object)
    w.BeginNdArray({}, "O8", "|", 63);
    w.EmptyList();

    w.BeginOrderedDict();
    w.String("rotation");
    w.TensorDict({ n, 4 }, "f4", "float32", mRotations.data(), mRotations.size() * sizeof(float));
    w.String("root_translation");
    w.TensorDict({ 3 }, "f4", "float32", rootTranslation, sizeof(rootTranslation));

    w.String("skeleton_tree");
    w.BeginOrderedDict();
    w.String("node_names");
    w.EmptyList();
    w.Mark();
    for (const std::string &name : mNames) {
        w.String(name);
    }
    w.Appends();
    w.String("parent_indices");
    w.TensorDict({ n }, "i8", "int64", mParentIndices.data(), mParentIndices.size() * sizeof(int64_t));
    w.String("local_translation");
    w.TensorDict({ n, 3 }, "f4", "float32", mTranslations.data(), mTranslations.size() * sizeof(float));
    w.EndOrderedDict();

    w.String("is_local");
    w.Bool(true);
    w.String("__name__");
    w.String("SkeletonState");
    w.EndOrderedDict();

    w.Append(); // list.append(ordered_dict)
    w.EndNdArray();
    w.Stop();

    // NPY v1.0 header, padded so the data starts on a 64 byte boundary.
    std::string header = "{'descr': '|O', 'fortran_order': False, 'shape': (), }";
    const size_t kPrefixSize = 10; // magic(6) + version(2) + header_len(2)
    while ((kPrefixSize + header.size() + 1) % 64 != 0) {
        header += ' ';
    }
    header += '\n';

    mOutput.clear();
    mOutput.reserve(kPrefixSize + header.size() + w.out.size());
    const uint8_t magic[] = { 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0 };
    mOutput.insert(mOutput.end(), magic, magic + sizeof(magic));
    mOutput.push_back(static_cast<uint8_t>(header.size() & 0xff));
    mOutput.push_back(static_cast<uint8_t>((header.size() >> 8) & 0xff));
    mOutput.insert(mOutput.end(), header.begin(), header.end());
    mOutput.insert(mOutput.end(), w.out.begin(), w.out.end());
}

#endif // !ASSIMP_BUILD_NO_EXPORT && !ASSIMP_BUILD_NO_NPY_EXPORTER
