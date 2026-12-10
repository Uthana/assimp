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

#ifndef ASSIMP_BUILD_NO_NPY_IMPORTER

#include "NPYLoader.h"
#include <assimp/SkeletonMeshBuilder.h>
#include <assimp/importerdesc.h>
#include <assimp/scene.h>
#include <assimp/DefaultLogger.hpp>
#include <assimp/IOSystem.hpp>
#include <assimp/Importer.hpp>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace Assimp {

static constexpr aiImporterDesc desc = {
    "NPY Importer (poselib SkeletonState)",
    "",
    "",
    "",
    aiImporterFlags_SupportBinaryFlavour,
    0,
    0,
    0,
    0,
    "npy"
};

namespace {

enum PickleType {
    kPickleNone,
    kPickleInt,
    kPickleFloat,
    kPickleBool,
    kPickleString,
    kPickleBytes,
    kPickleList,
    kPickleDict,
    kPickleTuple,
    kPickleNumpyArray,
};

struct PickleValue {
    PickleType type = kPickleNone;
    int64_t int_val = 0;
    double float_val = 0.0;
    bool bool_val = false;
    std::string str_val;
    std::vector<uint8_t> bytes_val;
    std::vector<PickleValue> list_val; // also used for tuples
    std::vector<std::pair<std::string, PickleValue>> dict_val;
    // numpy array reconstruction info
    std::string np_dtype;
    std::vector<int64_t> np_shape;
    std::vector<uint8_t> np_data;

    const PickleValue *DictGet(const std::string &key) const {
        for (const auto &kv : dict_val) {
            if (kv.first == key) {
                return &kv.second;
            }
        }
        return nullptr;
    }
};

// Minimal pickle VM: understands just enough opcodes (protocols 2-5) to rebuild the
// dicts, lists, strings and numpy arrays numpy.save() emits for a SkeletonState.
// Every read and stack access is bounds checked; malformed input throws.
struct PickleParser {
    const uint8_t *data = nullptr;
    size_t size = 0;
    size_t pos = 0;
    std::vector<PickleValue> stack;
    std::vector<size_t> marks;
    std::vector<PickleValue> memo;

    AI_WONT_RETURN static void Fail(const char *msg) AI_WONT_RETURN_SUFFIX {
        throw DeadlyImportError("NPY: malformed pickle data: ", msg);
    }

    void Need(size_t n) const {
        if (n > size - pos) {
            Fail("unexpected end of data");
        }
    }
    uint8_t ReadByte() {
        Need(1);
        return data[pos++];
    }
    uint16_t ReadU16() {
        Need(2);
        uint16_t v = static_cast<uint16_t>(data[pos] | (data[pos + 1] << 8));
        pos += 2;
        return v;
    }
    uint32_t ReadU32() {
        Need(4);
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            v |= static_cast<uint32_t>(data[pos++]) << (i * 8);
        }
        return v;
    }
    int32_t ReadI32() { return static_cast<int32_t>(ReadU32()); }
    uint64_t ReadU64() {
        Need(8);
        uint64_t v = 0;
        for (int i = 0; i < 8; i++) {
            v |= static_cast<uint64_t>(data[pos++]) << (i * 8);
        }
        return v;
    }
    double ReadF64() {
        // big-endian double (pickle BINFLOAT)
        Need(8);
        uint64_t v = 0;
        for (int i = 7; i >= 0; i--) {
            v |= static_cast<uint64_t>(data[pos++]) << (i * 8);
        }
        double d;
        memcpy(&d, &v, 8);
        return d;
    }
    size_t CheckLen(uint64_t len) const {
        if (len > size - pos) {
            Fail("length exceeds data");
        }
        return static_cast<size_t>(len);
    }
    std::string ReadString(uint64_t len) {
        size_t n = CheckLen(len);
        std::string s(reinterpret_cast<const char *>(data + pos), n);
        pos += n;
        return s;
    }
    std::vector<uint8_t> ReadBytes(uint64_t len) {
        size_t n = CheckLen(len);
        std::vector<uint8_t> b(data + pos, data + pos + n);
        pos += n;
        return b;
    }
    std::string ReadLine() {
        std::string s;
        while (true) {
            char c = static_cast<char>(ReadByte());
            if (c == '\n') {
                return s;
            }
            s += c;
        }
    }

    PickleValue Pop() {
        if (stack.empty() || (!marks.empty() && stack.size() <= marks.back())) {
            Fail("stack underflow");
        }
        PickleValue v = std::move(stack.back());
        stack.pop_back();
        return v;
    }
    PickleValue &Top() {
        if (stack.empty()) {
            Fail("stack underflow");
        }
        return stack.back();
    }
    size_t PopMark() {
        if (marks.empty()) {
            Fail("missing mark");
        }
        size_t mark = marks.back();
        marks.pop_back();
        if (mark > stack.size()) {
            Fail("bad mark");
        }
        return mark;
    }
    void Push(PickleType type) {
        PickleValue v;
        v.type = type;
        stack.push_back(std::move(v));
    }
    void PushString(std::string s) {
        PickleValue v;
        v.type = kPickleString;
        v.str_val = std::move(s);
        stack.push_back(std::move(v));
    }
    void PushBytes(std::vector<uint8_t> b) {
        PickleValue v;
        v.type = kPickleBytes;
        v.bytes_val = std::move(b);
        stack.push_back(std::move(v));
    }
    void PushInt(int64_t i) {
        PickleValue v;
        v.type = kPickleInt;
        v.int_val = i;
        stack.push_back(std::move(v));
    }
    void PushTupleN(size_t n) {
        if (stack.size() < n || (!marks.empty() && stack.size() - n < marks.back())) {
            Fail("stack underflow");
        }
        PickleValue v;
        v.type = kPickleTuple;
        v.list_val.assign(std::make_move_iterator(stack.end() - n), std::make_move_iterator(stack.end()));
        stack.resize(stack.size() - n);
        stack.push_back(std::move(v));
    }
    void Memoize(size_t idx) {
        if (idx > memo.size() + 1024 * 1024) {
            Fail("memo index too large");
        }
        if (memo.size() <= idx) {
            memo.resize(idx + 1);
        }
        memo[idx] = Top();
    }
    void MemoGet(size_t idx) {
        if (idx >= memo.size()) {
            Fail("memo index out of range");
        }
        stack.push_back(memo[idx]);
    }

    void Parse() {
        while (true) {
            uint8_t op = ReadByte();
            switch (op) {
            case 0x80: // PROTO
                ReadByte();
                break;
            case 0x95: // FRAME
                ReadU64();
                break;
            case '.': // STOP
                return;
            case '(': // MARK
                marks.push_back(stack.size());
                break;
            case ')': // EMPTY_TUPLE
                Push(kPickleTuple);
                break;
            case 0x85: // TUPLE1
                PushTupleN(1);
                break;
            case 0x86: // TUPLE2
                PushTupleN(2);
                break;
            case 0x87: // TUPLE3
                PushTupleN(3);
                break;
            case 't': // TUPLE (from mark)
            case 'l': { // LIST (from mark)
                size_t mark = PopMark();
                PickleValue v;
                v.type = (op == 't') ? kPickleTuple : kPickleList;
                v.list_val.assign(std::make_move_iterator(stack.begin() + mark), std::make_move_iterator(stack.end()));
                stack.resize(mark);
                stack.push_back(std::move(v));
                break;
            }
            case ']': // EMPTY_LIST
                Push(kPickleList);
                break;
            case 'e': { // APPENDS
                size_t mark = PopMark();
                if (mark == 0) {
                    Fail("APPENDS without list");
                }
                PickleValue &list = stack[mark - 1];
                for (size_t i = mark; i < stack.size(); i++) {
                    list.list_val.push_back(std::move(stack[i]));
                }
                stack.resize(mark);
                break;
            }
            case 'a': { // APPEND
                PickleValue item = Pop();
                Top().list_val.push_back(std::move(item));
                break;
            }
            case '}': // EMPTY_DICT
                Push(kPickleDict);
                break;
            case 'u': { // SETITEMS
                size_t mark = PopMark();
                if (mark == 0 || (stack.size() - mark) % 2 != 0) {
                    Fail("bad SETITEMS");
                }
                PickleValue &dict = stack[mark - 1];
                for (size_t i = mark; i < stack.size(); i += 2) {
                    dict.dict_val.emplace_back(stack[i].str_val, std::move(stack[i + 1]));
                }
                stack.resize(mark);
                break;
            }
            case 's': { // SETITEM
                PickleValue val = Pop();
                PickleValue key = Pop();
                Top().dict_val.emplace_back(key.str_val, std::move(val));
                break;
            }
            case 0x8c: // SHORT_BINUNICODE
                PushString(ReadString(ReadByte()));
                break;
            case 'X': // BINUNICODE
                PushString(ReadString(ReadU32()));
                break;
            case 0x8d: // BINUNICODE8
                PushString(ReadString(ReadU64()));
                break;
            case 'C': // SHORT_BINBYTES
                PushBytes(ReadBytes(ReadByte()));
                break;
            case 'B': // BINBYTES
                PushBytes(ReadBytes(ReadU32()));
                break;
            case 0x8e: // BINBYTES8
                PushBytes(ReadBytes(ReadU64()));
                break;
            case 'K': // BININT1
                PushInt(ReadByte());
                break;
            case 'M': // BININT2
                PushInt(ReadU16());
                break;
            case 'J': // BININT
                PushInt(ReadI32());
                break;
            case 'G': { // BINFLOAT
                PickleValue v;
                v.type = kPickleFloat;
                v.float_val = ReadF64();
                stack.push_back(std::move(v));
                break;
            }
            case 0x88: // NEWTRUE
            case 0x89: { // NEWFALSE
                PickleValue v;
                v.type = kPickleBool;
                v.bool_val = (op == 0x88);
                stack.push_back(std::move(v));
                break;
            }
            case 'N': // NONE
                Push(kPickleNone);
                break;
            case 'c': { // GLOBAL
                std::string module = ReadLine();
                std::string name = ReadLine();
                PushString(module + "." + name);
                break;
            }
            case 0x93: { // STACK_GLOBAL
                PickleValue name = Pop();
                PickleValue module = Pop();
                PushString(module.str_val + "." + name.str_val);
                break;
            }
            case 'R': { // REDUCE
                PickleValue args = Pop();
                PickleValue callable = Pop();
                const std::string &fn = callable.str_val;
                if (fn.find("_reconstruct") != std::string::npos || fn.find("scalar") != std::string::npos) {
                    // numpy.core.multiarray._reconstruct / numpy._core.multiarray._reconstruct
                    Push(kPickleNumpyArray);
                } else if (fn.find("OrderedDict") != std::string::npos) {
                    PickleValue v;
                    v.type = kPickleDict;
                    if (args.type == kPickleTuple && !args.list_val.empty() &&
                            args.list_val[0].type == kPickleList) {
                        // OrderedDict([(k, v), ...])
                        for (auto &pair : args.list_val[0].list_val) {
                            if (pair.type == kPickleTuple && pair.list_val.size() == 2) {
                                v.dict_val.emplace_back(pair.list_val[0].str_val, std::move(pair.list_val[1]));
                            }
                        }
                    }
                    stack.push_back(std::move(v));
                } else if (fn.find("dtype") != std::string::npos) {
                    // numpy.dtype('f4', False, True): keep just the type code
                    std::string code;
                    if (args.type == kPickleTuple && !args.list_val.empty()) {
                        code = args.list_val[0].str_val;
                    }
                    PushString(code);
                } else {
                    Push(kPickleNone);
                }
                break;
            }
            case 0x81: { // NEWOBJ
                PickleValue args = Pop();
                PickleValue cls = Pop();
                if (cls.str_val.find("ndarray") != std::string::npos) {
                    Push(kPickleNumpyArray);
                } else if (cls.str_val.find("dtype") != std::string::npos) {
                    std::string code;
                    if (args.type == kPickleTuple && !args.list_val.empty()) {
                        code = args.list_val[0].str_val;
                    }
                    PushString(code);
                } else {
                    Push(kPickleNone);
                }
                break;
            }
            case 'b': { // BUILD
                PickleValue state = Pop();
                PickleValue &obj = Top();
                // numpy array state is (version, shape, dtype, fortran_order, data)
                if (obj.type == kPickleNumpyArray && state.type == kPickleTuple && state.list_val.size() >= 5) {
                    if (state.list_val[1].type == kPickleTuple) {
                        for (const auto &dim : state.list_val[1].list_val) {
                            obj.np_shape.push_back(dim.int_val);
                        }
                    }
                    if (state.list_val[2].type == kPickleString) {
                        obj.np_dtype = state.list_val[2].str_val;
                    }
                    PickleValue &payload = state.list_val[4];
                    if (payload.type == kPickleBytes) {
                        obj.np_data = std::move(payload.bytes_val);
                    } else if (payload.type == kPickleList && payload.list_val.size() == 1) {
                        // 0-d object array (e.g. wrapping the SkeletonState OrderedDict): unwrap it
                        PickleValue inner = std::move(payload.list_val[0]);
                        obj = std::move(inner);
                    }
                }
                break;
            }
            case 'q': // BINPUT
                Memoize(ReadByte());
                break;
            case 'r': // LONG_BINPUT
                Memoize(ReadU32());
                break;
            case 0x94: // MEMOIZE
                Memoize(memo.size());
                break;
            case 'h': // BINGET
                MemoGet(ReadByte());
                break;
            case 'j': // LONG_BINGET
                MemoGet(ReadU32());
                break;
            case '0': // POP
                Pop();
                break;
            case '2': // DUP
                stack.push_back(Top());
                break;
            default:
                throw DeadlyImportError("NPY: unsupported pickle opcode ", static_cast<int>(op), " at offset ", pos - 1);
            }
        }
    }
};

// Look up dict[key]["arr"] and check it is a numpy array.
const PickleValue &GetTensor(const PickleValue &dict, const char *key) {
    const PickleValue *tensor = dict.DictGet(key);
    const PickleValue *arr = tensor ? tensor->DictGet("arr") : nullptr;
    if (!arr || arr->type != kPickleNumpyArray) {
        throw DeadlyImportError("NPY: missing array '", key, "'");
    }
    return *arr;
}

// Convert a numeric numpy array to doubles, checking it holds exactly `count` elements.
std::vector<double> ToDoubles(const PickleValue &arr, size_t count, const char *what) {
    const std::string &dt = arr.np_dtype;
    size_t itemSize = 0;
    if (dt == "f4" || dt == "i4") {
        itemSize = 4;
    } else if (dt == "f8" || dt == "i8") {
        itemSize = 8;
    } else {
        throw DeadlyImportError("NPY: unsupported dtype '", dt, "' for ", what);
    }
    if (arr.np_data.size() != count * itemSize) {
        throw DeadlyImportError("NPY: wrong data size for ", what);
    }
    std::vector<double> out(count);
    const uint8_t *p = arr.np_data.data();
    for (size_t i = 0; i < count; ++i, p += itemSize) {
        if (dt == "f4") {
            float f;
            memcpy(&f, p, 4);
            out[i] = f;
        } else if (dt == "f8") {
            memcpy(&out[i], p, 8);
        } else if (dt == "i4") {
            int32_t v;
            memcpy(&v, p, 4);
            out[i] = v;
        } else {
            int64_t v;
            memcpy(&v, p, 8);
            out[i] = static_cast<double>(v);
        }
    }
    return out;
}

} // anonymous namespace

// ------------------------------------------------------------------------------------------------
bool NPYImporter::CanRead(const std::string &pFile, IOSystem *pIOHandler, bool /*checkSig*/) const {
    static const uint8_t magic[] = { 0x93, 'N', 'U', 'M', 'P', 'Y' };
    return CheckMagicToken(pIOHandler, pFile, magic, 1, 0, sizeof(magic));
}

// ------------------------------------------------------------------------------------------------
const aiImporterDesc *NPYImporter::GetInfo() const {
    return &desc;
}

// ------------------------------------------------------------------------------------------------
void NPYImporter::SetupProperties(const Importer *pImp) {
    mNoSkeletonMesh = pImp->GetPropertyInteger(AI_CONFIG_IMPORT_NO_SKELETON_MESHES, 0) != 0;
}

// ------------------------------------------------------------------------------------------------
void NPYImporter::InternReadFile(const std::string &pFile, aiScene *pScene, IOSystem *pIOHandler) {
    std::unique_ptr<IOStream> file(pIOHandler->Open(pFile, "rb"));
    if (file == nullptr) {
        throw DeadlyImportError("Failed to open file ", pFile, ".");
    }
    const size_t fileSize = file->FileSize();
    std::vector<uint8_t> buffer(fileSize);
    if (fileSize == 0 || file->Read(buffer.data(), 1, fileSize) != fileSize) {
        throw DeadlyImportError("NPY: failed to read ", pFile);
    }

    // NPY header: \x93NUMPY, major, minor, header_len (u16 for v1, u32 for v2+), header text
    if (fileSize < 10 || memcmp(buffer.data(), "\x93NUMPY", 6) != 0) {
        throw DeadlyImportError("NPY: invalid header in ", pFile);
    }
    const uint8_t major = buffer[6];
    size_t dataOffset;
    if (major == 1) {
        dataOffset = 10 + (buffer[8] | (buffer[9] << 8));
    } else {
        if (fileSize < 12) {
            throw DeadlyImportError("NPY: invalid header in ", pFile);
        }
        dataOffset = 12 + (static_cast<size_t>(buffer[8]) | (static_cast<size_t>(buffer[9]) << 8) |
                                  (static_cast<size_t>(buffer[10]) << 16) | (static_cast<size_t>(buffer[11]) << 24));
    }
    if (dataOffset >= fileSize) {
        throw DeadlyImportError("NPY: no data in ", pFile);
    }
    const std::string header(reinterpret_cast<const char *>(buffer.data()), dataOffset);
    if (header.find("'|O'") == std::string::npos) {
        throw DeadlyImportError("NPY: only pickled SkeletonState files are supported (expected dtype '|O')");
    }

    PickleParser parser;
    parser.data = buffer.data() + dataOffset;
    parser.size = fileSize - dataOffset;
    parser.Parse();
    if (parser.stack.empty() || parser.stack.back().type != kPickleDict) {
        throw DeadlyImportError("NPY: expected a SkeletonState dict at top level");
    }
    const PickleValue &od = parser.stack.back();

    // rotation: float [n, 4] quaternions (x, y, z, w)
    const PickleValue &rotArr = GetTensor(od, "rotation");
    if (rotArr.np_shape.size() != 2 || rotArr.np_shape[1] != 4 || rotArr.np_shape[0] <= 0) {
        throw DeadlyImportError("NPY: unexpected rotation shape");
    }
    const size_t numJoints = static_cast<size_t>(rotArr.np_shape[0]);
    const std::vector<double> rot = ToDoubles(rotArr, numJoints * 4, "rotation");
    const std::vector<double> rootTrans = ToDoubles(GetTensor(od, "root_translation"), 3, "root_translation");

    const PickleValue *tree = od.DictGet("skeleton_tree");
    if (!tree || tree->type != kPickleDict) {
        throw DeadlyImportError("NPY: missing 'skeleton_tree'");
    }
    const PickleValue *names = tree->DictGet("node_names");
    if (!names || names->type != kPickleList || names->list_val.size() != numJoints) {
        throw DeadlyImportError("NPY: missing or mismatched 'node_names'");
    }
    const std::vector<double> parentsD = ToDoubles(GetTensor(*tree, "parent_indices"), numJoints, "parent_indices");
    const std::vector<double> localTrans = ToDoubles(GetTensor(*tree, "local_translation"), numJoints * 3, "local_translation");

    const PickleValue *isLocalVal = od.DictGet("is_local");
    const bool isLocal = isLocalVal && isLocalVal->bool_val;

    // Parents must precede children (poselib guarantees this); it also rules out cycles.
    std::vector<int> parents(numJoints);
    for (size_t i = 0; i < numJoints; ++i) {
        parents[i] = static_cast<int>(parentsD[i]);
        if (parents[i] >= static_cast<int>(i) || parents[i] < -1) {
            throw DeadlyImportError("NPY: invalid parent index for joint ", i);
        }
    }

    // Translations are always local; joint 0 uses root_translation.
    std::vector<aiVector3D> translations(numJoints);
    std::vector<aiQuaternion> rotations(numJoints);
    for (size_t i = 0; i < numJoints; ++i) {
        const double *t = (i == 0) ? rootTrans.data() : &localTrans[i * 3];
        translations[i] = aiVector3D(static_cast<ai_real>(t[0]), static_cast<ai_real>(t[1]), static_cast<ai_real>(t[2]));
        const double *q = &rot[i * 4];
        rotations[i] = aiQuaternion(static_cast<ai_real>(q[3]), static_cast<ai_real>(q[0]),
                static_cast<ai_real>(q[1]), static_cast<ai_real>(q[2]));
        rotations[i].Normalize();
    }

    std::vector<aiMatrix4x4> localXforms(numJoints);
    const aiVector3D one(1, 1, 1);
    if (isLocal) {
        for (size_t i = 0; i < numJoints; ++i) {
            localXforms[i] = aiMatrix4x4(one, rotations[i], translations[i]);
        }
    } else {
        // Rotations are global: local = inverse(parent_global) * global, where each global
        // transform pairs the global rotation with the joint's local translation (matches the
        // python mat4_from_trs -> inv(parent) @ child -> mat4_to_trs conversion).
        std::vector<aiMatrix4x4> globalXforms(numJoints);
        for (size_t i = 0; i < numJoints; ++i) {
            globalXforms[i] = aiMatrix4x4(one, rotations[i], translations[i]);
        }
        for (size_t i = 0; i < numJoints; ++i) {
            if (parents[i] >= 0) {
                aiMatrix4x4 parentInv = globalXforms[parents[i]];
                parentInv.Inverse();
                localXforms[i] = parentInv * globalXforms[i];
            } else {
                localXforms[i] = globalXforms[i];
            }
        }
    }

    // Build the node hierarchy.
    std::vector<aiNode *> nodes(numJoints);
    std::vector<std::vector<aiNode *>> children(numJoints);
    std::vector<aiNode *> roots;
    for (size_t i = 0; i < numJoints; ++i) {
        nodes[i] = new aiNode(names->list_val[i].str_val);
        nodes[i]->mTransformation = localXforms[i];
        if (parents[i] >= 0) {
            children[parents[i]].push_back(nodes[i]);
        } else {
            roots.push_back(nodes[i]);
        }
    }
    for (size_t i = 0; i < numJoints; ++i) {
        if (!children[i].empty()) {
            nodes[i]->addChildren(static_cast<unsigned int>(children[i].size()), children[i].data());
        }
    }
    if (roots.size() == 1) {
        pScene->mRootNode = roots[0];
    } else {
        ASSIMP_LOG_WARN("NPY: skeleton has ", roots.size(), " root joints, adding a common root node");
        pScene->mRootNode = new aiNode("NPY_Root");
        pScene->mRootNode->addChildren(static_cast<unsigned int>(roots.size()), roots.data());
    }

    if (mNoSkeletonMesh) {
        pScene->mFlags |= AI_SCENE_FLAGS_INCOMPLETE;
    } else {
        // build a dummy mesh for the skeleton so that we see something at least
        SkeletonMeshBuilder meshBuilder(pScene);
    }
}

} // namespace Assimp

#endif // !! ASSIMP_BUILD_NO_NPY_IMPORTER
