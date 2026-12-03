// Minimal GLB reader for the node-visibility bake: split a .glb into its JSON
// and binary chunks, decode accessors, and pull one triangle soup (positions +
// indices) out of every mesh primitive. No dependencies.

const COMPONENT = {
  5120: { name: "BYTE", bytes: 1 },
  5121: { name: "UNSIGNED_BYTE", bytes: 1 },
  5122: { name: "SHORT", bytes: 2 },
  5123: { name: "UNSIGNED_SHORT", bytes: 2 },
  5125: { name: "UNSIGNED_INT", bytes: 4 },
  5126: { name: "FLOAT", bytes: 4 },
};

const TYPE_COMPONENTS = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT2: 4,
  MAT3: 9,
  MAT4: 16,
};

/** Split a GLB buffer into { json, bin }. Walks all chunks (robust to padding). */
export function parseGLB(buffer) {
  const dv = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== 0x46546c67) throw new Error("not a GLB (bad magic)");
  const length = dv.getUint32(8, true);
  let off = 12;
  let json = null;
  let bin = null;
  while (off < length) {
    const chunkLen = dv.getUint32(off, true);
    const chunkType = dv.getUint32(off + 4, true);
    const payload = buffer.subarray(off + 8, off + 8 + chunkLen);
    if (chunkType === 0x4e4f534a) {
      json = JSON.parse(new TextDecoder("utf-8").decode(payload));
    } else if (chunkType === 0x004e4942) {
      bin = payload;
    }
    off += 8 + chunkLen;
  }
  if (!json) throw new Error("GLB has no JSON chunk");
  return { json, bin };
}

function readComponent(bin, byteIdx, componentType) {
  switch (componentType) {
    case 5120:
      return bin.readInt8(byteIdx);
    case 5121:
      return bin.readUInt8(byteIdx);
    case 5122:
      return bin.readInt16LE(byteIdx);
    case 5123:
      return bin.readUInt16LE(byteIdx);
    case 5125:
      return bin.readUInt32LE(byteIdx);
    case 5126:
      return bin.readFloatLE(byteIdx);
    default:
      throw new Error(`unsupported componentType ${componentType}`);
  }
}

/**
 * Read an accessor into a flat number[], honouring the bufferView's
 * byteOffset and byteStride (interleaved attrs). Returns a plain array
 * so the result composes cleanly into the positions/indices soup.
 */
export function readAccessor(json, bin, accessorIndex) {
  const acc = json.accessors[accessorIndex];
  const comp = COMPONENT[acc.componentType];
  if (!comp) throw new Error(`unsupported componentType ${acc.componentType}`);
  const numComponents = TYPE_COMPONENTS[acc.type];
  if (!numComponents) throw new Error(`unsupported accessor type ${acc.type}`);

  const view = json.bufferViews[acc.bufferView];
  const baseOffset = (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const count = acc.count;
  const elemBytes = comp.bytes * numComponents;
  const stride = view.byteStride ?? elemBytes;

  const out = new Array(count * numComponents);
  for (let i = 0; i < count; i++) {
    const elemStart = baseOffset + i * stride;
    for (let c = 0; c < numComponents; c++) {
      out[i * numComponents + c] = readComponent(
        bin,
        elemStart + c * comp.bytes,
        acc.componentType,
      );
    }
  }
  return out;
}

/**
 * Merge every triangle-mode primitive in the GLB into a single
 * { positions: number[], indices: number[] } soup in mesh-local space.
 * Vertices from each primitive are concatenated and indices rebased.
 * (The collision GLB is a single mesh today, but we handle N primitives
 * so the bake is portable to other arenas.)
 */
export function extractMesh(json, bin) {
  const positions = [];
  const indices = [];

  for (const mesh of json.meshes ?? []) {
    for (const prim of mesh.primitives ?? []) {
      // mode 4 = TRIANGLES (also the default when undefined)
      if (prim.mode !== undefined && prim.mode !== 4) continue;
      const posAccIdx = prim.attributes?.POSITION;
      if (posAccIdx === undefined) continue;

      const base = positions.length / 3;
      const pos = readAccessor(json, bin, posAccIdx);
      for (let i = 0; i < pos.length; i++) positions.push(pos[i]);

      if (prim.indices !== undefined) {
        const idx = readAccessor(json, bin, prim.indices);
        for (let i = 0; i < idx.length; i++) indices.push(base + idx[i]);
      } else {
        // non-indexed: synthesise a sequential index list
        const vertCount = pos.length / 3;
        for (let i = 0; i < vertCount; i++) indices.push(base + i);
      }
    }
  }

  return { positions, indices };
}
