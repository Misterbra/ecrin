import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';

test('le calcul compilé se suffit à lui-même et reproduit le vecteur f64', async () => {
    const bytes=await readFile(new URL('../../../target/oss/witness.wasm',import.meta.url));
    const {module,instance}=await WebAssembly.instantiate(bytes,{});
    assert.deepEqual(WebAssembly.Module.imports(module),[]);
    const api=instance.exports;
    assert.ok(api.witness_next(1)<0);
    for(let i=0;i<3;i++) {
        assert.equal(api.witness_open(),0);
        const plan=[1,2,3,13,156,140,125,156,125,125,156,38,20,53];
        const got=plan.map(x=>api.witness_next(x));
        assert.deepEqual(got,[127,127,13,156,140,125,156,125,125,156,38,20,53,247]);
        assert.equal(api.witness_count(),14);
        assert.equal(api.witness_next(256),-1);
        assert.equal(api.witness_count(),14);
        assert.ok(api.witness_check()===1);
    }
});
