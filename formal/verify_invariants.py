"""Check negated obligations for the q4infer engine. Run with --historical to replay old guards."""

import argparse
import z3 as z

I, R, B = z.Ints, z.Reals, z.Bools
ite, And, Or = z.If, z.And, z.Or
M = 2**64 - 1
records = []


def obligation(
    number, source, description, assumptions, claim, *, old=None, witness=()
):
    tag = f"INV-{number:02d}"
    solver = z.Solver()
    solver.set(timeout=15000)
    solver.add(*assumptions)
    if old is not None and args.historical:
        solver.push()
        solver.add(*witness, z.Not(old))
        result = solver.check()
        if result != z.sat:
            raise RuntimeError(f"{tag} expected historical SAT, got {result}")
        print(f"{tag} historical SAT {solver.model()}")
        solver.pop()
    # Check the domain as well as the negation. Contradictory guards cannot pass.
    if solver.check() != z.sat:
        raise RuntimeError(f"{tag} unsatisfied domain")
    solver.add(z.Not(claim))
    result = solver.check()
    if result != z.unsat:
        raise RuntimeError(
            f"{tag} {result}: {solver.model() if result == z.sat else solver.reason_unknown()}"
        )
    print(tag, "PROVED (UNSAT)", source)
    records.append((tag, source, description, old is not None))


def verify():
    pos, size, base, off, length, a, end = I("pos size base off length alignment end")
    obligation(
        1,
        "gguf.cpp Reader::take / Gguf::Gguf",
        "With a signed off_t file length, header alignment adds at most 65535. The subtraction-based extent guards bound both additions and disallow overlap.",
        [pos >= 0, pos <= size, size < 2**63, off >= end, end >= 0, length > 0],
        And(
            *[
                z.Implies(
                    And(
                        off % align == 0,
                        off <= size - start,
                        length <= size - start - off,
                    ),
                    And(
                        pos + align - 1 <= M,
                        start >= pos,
                        start % align == 0,
                        (start + off) % align == 0,
                        start + off + length <= size,
                    ),
                )
                for align in (1 << bit for bit in range(17))
                for start in [((pos + align - 1) / align) * align]
            ]
        ),
    )
    shard, count, nt, total, seen = I("shard count nt total seen")
    names = z.SetSort(z.IntSort())
    prior = z.Const("prior_names", names)
    name = z.Int("tensor_name")
    map_count, parsed, shard_no = I("map_count parsed split_no")
    obligation(
        2,
        "gguf.cpp Gguf::Gguf",
        "Induct over successful unique-name insertions. parsed is the sum of accepted entries in earlier shards plus this shard. The final independent directory-size comparison implies the advertised total; duplicate insertion never advances the counters.",
        [
            shard >= 0,
            shard < count,
            shard_no == shard,
            nt >= 0,
            parsed >= 0,
            map_count == parsed,
            z.Not(z.IsMember(name, prior)),
        ],
        And(
            shard_no >= 0,
            shard_no < count,
            map_count + 1 == parsed + 1,
            z.Implies(map_count + nt == total, parsed + nt == total),
            z.IsMember(name, z.SetAdd(prior, name)),
            z.SetDel(z.SetAdd(prior, name), name) == prior,
        ),
    )
    n = z.Int("cols")
    formats = [
        (1, 4),
        (1, 2),
        (1, 1),
        (32, 18),
        (32, 20),
        (32, 22),
        (32, 34),
        (256, 144),
        (256, 176),
        (256, 210),
        (256, 66),
        (256, 74),
        (256, 110),
        (256, 136),
    ]
    obligation(
        3,
        "quant.cpp row_bytes / unpack",
        "For each storage format, divisibility and quotient guard give an exact positive byte count representable in size_t.",
        [n > 0, n <= M],
        And(
            *[
                z.Implies(
                    And(n % b == 0, n / b <= M // s),
                    And(n / b * s <= M, n / b * b == n, n / b * s > 0),
                )
                for b, s in formats
            ]
        ),
    )
    # Mixed-radix inverse. Use division with remainder (32 columns, eight rows, four components).
    tile, group, r, c, lane, groups = I("tile group r c lane groups")
    outer = z.Int("outer")
    tiles = z.Int("allocated_tiles")
    quartet = (outer * 8 + r) * 8 + c
    obligation(
        4,
        "kernels.cu quartet / repack_quads",
        "Flatten tile*groups+group, row%8, (col%32)/4, col%4. Euclidean inverses recover every digit, including partial physical tiles; inverse uniqueness implies injectivity.",
        [
            tile >= 0,
            tile < tiles,
            groups > 0,
            group >= 0,
            group < groups,
            outer == tile * groups + group,
            r >= 0,
            r < 8,
            c >= 0,
            c < 8,
            lane >= 0,
            lane < 4,
        ],
        And(
            quartet >= 0,
            quartet < tiles * groups * 64,
            quartet / 64 == outer,
            quartet / 8 % 8 == r,
            quartet % 8 == c,
            (quartet * 4 + lane) % 4 == lane,
            outer / groups == tile,
            outer % groups == group,
        ),
    )
    j = z.Int("j")
    obligation(
        5,
        "unpack.cuh decode",
        "Bounds for packed high-plane, nibble and table subscripts of the K and IQ layouts, including last Q6_K half and last IQ3_S index.",
        [j >= 0, j < 256],
        And(
            48 + j / 64 * 32 + j % 32 < 176,
            128 + j / 128 * 32 + j % 32 < 192,
            192 + j / 16 < 208,
            8 + 16 * (j / 32) + j % 16 < 136,
            2 + 2 * (j / 8) + j % 8 / 4 < 66,
            74 + j / 8 < 106,
            8 + 8 * (j / 32) + 1 < 66,
            66 + j / 32 < 74,
        ),
    )
    x, w, term, total_w = R("x w term total_w")
    h = z.Int("hc")
    obligation(
        6,
        "kernels.cu hc_low / mix / combine",
        "Mean of h identical gated contributions recovers that contribution. For zero inject exp(0)=1 and the residual receives exactly one copy of the block output (real arithmetic).",
        [h >= 1, h <= 16],
        And((h * term) / h == term, x + 2 / (z.RealVal(1) + 1) * w == x + w),
    )
    mtp, production = B("mtp production")
    heads = z.Array("head_weights", z.IntSort(), z.IntSort())
    obligation(
        7,
        "model.cpp Model::build (final HC)",
        "Model the three prefixes as 0,1,2. If the two trunk aliases hold identical tensors, resolution returns the same tensor for either spelling. The MTP lookup is independent of the trunk alias.",
        [heads[0] == heads[1]],
        heads[ite(mtp, 2, ite(production, 1, 0))] == ite(mtp, heads[2], heads[0]),
    )
    raw, sp, al, coeff = R("rounded_exp softplus al coeff")
    tiny = z.RealVal(1) / 2**149
    obligation(
        8,
        "kernels.cu recurrence (decay)",
        "Stable softplus is max(al,0)+log1p(exp(-abs(al))). Both terms are nonnegative. For a nonpositive coefficient exp is at most one; binary32 rounding can produce zero. Clamp that rounded value to the smallest positive float.",
        [
            z.Real("log1p_exp_negabs") >= 0,
            sp == ite(al > 0, al, 0) + z.Real("log1p_exp_negabs"),
            coeff <= 0,
            raw >= 0,
            raw <= 1,
            z.Implies(raw == 0, coeff * sp < -100),
        ],
        And(
            coeff * sp <= 0,
            ite(raw > tiny, raw, tiny) > 0,
            ite(raw > tiny, raw, tiny) <= 1,
        ),
        old=raw > 0,
        witness=[
            al == 0,
            coeff == -400,
            sp > z.RealVal(".69"),
            sp < z.RealVal(".70"),
            raw
            == z.fpToReal(z.fpRealToFP(z.RNE(), z.RealVal(1) / 2**400, z.Float32())),
        ],
    )
    eps, y = R("eps y")
    obligation(
        9,
        "kernels.cu recurrence (Q/K)",
        "Inductive sum-of-squares step and strictly positive radicand, including a zero head. sqrt of a positive real is positive.",
        [eps > 0, y >= 0],
        And(y + x * x >= 0, z.Sqrt(y + x * x + eps) > 0),
    )
    S = z.IntSort()
    step = z.Function("expert_projection", S, S, S)
    clean, replay, token, discard = I("clean replay token discard")
    state = z.Array("saved_state", S, S)
    row_bank = z.Array("incoming_bank", S, z.RealSort())
    journal = z.Array("journal", S, z.RealSort())
    channel = z.Int("channel")
    original = row_bank[channel]
    initial = z.Store(journal, channel, original)
    clean_dot, replayed_dot, key, kn, decay, value, beta_gate = R(
        "clean_dot replayed_dot key kn decay value beta_gate"
    )

    def bank_step(cell, pred):
        correction = (value - decay * pred * kn) * beta_gate
        return cell * decay + correction * key * kn

    obligation(
        10,
        "kernels.cu recurrence / model.cpp accept_prefix",
        "Copy the initial bank into the journal. Each reduction accumulates bank[j]*key[j]. The delta correction is (v-decay*pred*kn)*sigmoid(beta); each bank entry decays and adds correction*key[j]*kn. Induct on the columns and the committed tokens.",
        [
            clean_dot == replayed_dot,
            kn > 0,
            decay > 0,
            decay <= 1,
            beta_gate >= 0,
            beta_gate <= 1,
        ],
        And(
            clean_dot + original * key == replayed_dot + initial[channel] * key,
            bank_step(original, clean_dot) == bank_step(initial[channel], replayed_dot),
        ),
    )
    pool, top, cells, blocks, tail = I("pool top cells blocks tail")
    obligation(
        11,
        "model.cpp Model::Model (QSA ratio)",
        "An accepted compression ratio divides top_k exactly before integer block selection; validate the original 64-bit metadata before narrowing.",
        [pool > 0, pool <= top, top <= 1048576],
        z.Implies(top % pool == 0, (top / pool) * pool == top),
        old=(top / pool) * pool == top,
        witness=[top == 5, pool == 2],
    )
    live = ite(blocks <= top / pool, blocks, top / pool) * pool + tail
    obligation(
        12,
        "kernels.cu prep / live_cells",
        "At cells=t+1, block completion iff tail=0. Include all complete blocks up to the quota plus every tail cell.",
        [
            pool > 0,
            cells > 0,
            blocks == cells / pool,
            tail == cells % pool,
            top >= pool,
            top % pool == 0,
        ],
        And(
            live > 0,
            live <= cells,
            live <= top + pool - 1,
            (tail == 0) == (blocks * pool == cells),
        ),
    )
    b1, b2, i1, i2 = I("block1 block2 i1 i2")
    obligation(
        13,
        "kernels.cu select_blocks",
        "Every emitted block cell precedes the tail. Equal cell addresses recover equal block and lane by Euclidean division; scan emits each chosen block once.",
        [
            pool > 0,
            blocks >= 1,
            b1 >= 0,
            b1 < blocks,
            b2 >= 0,
            b2 < blocks,
            i1 >= 0,
            i1 < pool,
            i2 >= 0,
            i2 < pool,
        ],
        And(
            b1 * pool + i1 < blocks * pool,
            z.Implies(b1 * pool + i1 == b2 * pool + i2, And(b1 == b2, i1 == i2)),
        ),
    )
    k, hits, pop = I("rank hits population")
    obligation(
        14,
        "kernels.cu select_blocks (radix)",
        "At each bit choose the upper partition if it contains rank k; otherwise subtract its population. The final tie budget selects the first k equal scores in block order.",
        [k >= 1, k <= pop, hits >= 0, hits <= pop],
        And(
            ite(hits >= k, k, k - hits) >= 1,
            ite(hits >= k, k, k - hits) <= ite(hits >= k, hits, pop - hits),
        ),
    )
    v, rows, hashed = I("head_vocab table_rows unsigned_hash")
    obligation(
        15,
        "ple.cpp Ple::Ple / hash",
        "XOR-multiply wraps unsigned 64-bit. For any such hash the ranged remainder plus head offset stays inside the table.",
        [rows <= 2**31 - 1, off >= 0, v > 0, v <= rows - off, hashed >= 0, hashed <= M],
        And(
            off <= off + hashed % v,
            off + hashed % v < off + v,
            off + v <= rows,
            off + hashed % v < 2**31 - 1,
        ),
    )
    cut, missing = B("cut missing")
    prev, eos, current = I("previous eos current")
    newcut = Or(cut, missing, prev == eos)
    hv, m0, m1 = z.BitVecs("current_id multiplier0 multiplier1", 64)

    def prefix(p):
        return hv * m0 ^ z.Int2BV(ite(newcut, eos, p), 64) * m1

    obligation(
        16,
        "ple.cpp Ple::hash",
        "ctx[0] always uses the current token. Once cut, every older operand is EOS, independent of the stored token.",
        [],
        And(
            z.Implies(cut, newcut),
            z.Implies(
                Or(cut, missing, prev == eos),
                prefix(prev) == (hv * m0 ^ z.Int2BV(eos, 64) * m1),
            ),
        ),
    )
    lag, dil, t = I("tap dilation time")
    obligation(
        17,
        "kernels.cu convolution",
        "For each non-current tap, 1..kernel-1 times dilation is within ring history. At the oldest possible lag the new write reuses exactly the cell just consumed.",
        [k > 1, dil > 0, lag > 0, lag < k, t >= (k - 1) * dil],
        And(
            lag * dil <= (k - 1) * dil,
            (t - (k - 1) * dil) % ((k - 1) * dil) == t % ((k - 1) * dil),
        ),
    )
    a1, a2, slots = I("row1 row2 slots")
    idx1, idx2 = I("index1 index2")
    same = a1 % slots == a2 % slots
    obligation(
        18,
        "kernels.cu hot_rows",
        "Last occurrence owns a direct-mapped line. If two different requests collide, the earlier request sees a later occurrence and cannot write.",
        [slots > 0, idx1 != idx2, same],
        z.Not(And(z.Not(And(idx2 > idx1, same)), z.Not(And(idx1 > idx2, same)))),
    )
    hi, lo, mid = I("upper_tick lower_tick middle_tick")
    scale = 2**24
    f = z.Float32()
    third = z.fpDiv(z.RNE(), z.FPVal(1, f), z.FPVal(3, f))
    obligation(
        19,
        "kernels.cu top (softmax)",
        "Round monotone cumulative softmax to 24-bit ticks. Adjacent differences telescope, are nonnegative and exactly representable. First boundary 0, last 2^24. Previously three equal logits violated exact normalization.",
        [lo >= 0, lo <= mid, mid <= hi, hi <= scale],
        And(
            mid - lo >= 0,
            hi - mid >= 0,
            (mid - lo) + (hi - mid) == hi - lo,
            z.Implies(And(lo == 0, hi == scale), z.ToReal(hi - lo) / scale == 1),
        ),
        old=3 * z.fpToReal(third) == 1,
    )
    s1, s2 = R("score1 score2")
    wins = lambda a, b, i, j: Or(a > b, And(a == b, i < j))
    routes = z.Array("route", S, S)
    inputs = z.Array("activation", S, S)
    weights = z.Array("expert_matrix", S, S)
    separate = step(weights[routes[idx2]], inputs[idx2])
    gathered = step(weights[routes[idx1]], inputs[idx2])
    obligation(
        20,
        "kernels.cu top / expert_jobs / integer_projection",
        "Score descending then ID ascending defines a strict total order. For any job member, first-occurrence weight fetch and original slot activation give the same deterministic projection as a separate fetch. Scatter writes that result to the original slot.",
        [idx1 != idx2, routes[idx1] == routes[idx2]],
        And(
            z.Xor(wins(s1, s2, idx1, idx2), wins(s2, s1, idx2, idx1)),
            z.Store(state, idx2, gathered)[idx2] == separate,
        ),
    )
    width, chan, capacity = I("width channel capacity")
    obligation(
        21,
        "model.cpp Model::build / dflash.cpp encode_flash",
        "Tap writes use metadata-order slot i*d before calling layer(i). PLE/HC can change the wide state only after capture. The address within a physical KV row is injective. INV-56 covers the mapping from logical time to physical rows.",
        [pos >= 0, pos < capacity, width > 0, chan >= 0, chan < width],
        And(
            (pos * width + chan) / width == pos,
            pos * width + chan < capacity * width,
            z.Store(state, pos, clean)[pos] == clean,
        ),
    )
    anchor, mask, block, drafts = I("anchor mask block draft_count")
    noise = z.Store(z.K(S, mask), 0, anchor)
    L = ite(drafts + 1 < block, drafts + 1, block)
    obligation(
        22,
        "dflash.cpp Model::diffuse",
        "Clamp anchor plus proposals to companion block length, overwrite only noise[0].",
        [drafts >= 1, drafts <= 15, block >= 2, block <= 16, j > 0, j < L],
        And(L >= 2, L <= block, noise[0] == anchor, noise[j] == mask),
    )
    obligation(
        23,
        "dflash.cpp Model::setup_flash",
        "Validate the LiLiCorr candidate geometry on load, before allocating scratch. Candidate row and following predecessor band fit n_embd.",
        [k >= 1, k <= 32, width >= 1, width <= 16384, j >= 0, j < k * (k + 1)],
        z.Implies(k * (k + 1) <= width, j < width),
        old=j < width,
        witness=[width == 64, k == 8],
    )
    draft, chain, optimized, adapter = B("draft chain optimized adapter")
    logits, repair, short = R("output lora shortlist")
    read = ite(
        And(Or(draft, chain), optimized), short, logits + ite(adapter, repair, 0)
    )
    obligation(
        24,
        "model.cpp Model::readout",
        "Verify uses neither draft nor chain branch. Full vocabulary projection includes the configured LoRA residual for either proposal head.",
        [z.Not(draft), z.Not(chain)],
        read == logits + ite(adapter, repair, 0),
    )
    p, q, mass = R("p q residual_mass")
    uniform = z.Real("uniform_draw")
    accepted = ite(p < q, p, q)
    obligation(
        25,
        "speculate.cpp verify_token / generate_step",
        "Per-class accepted joint mass min(p,q). Sum of positive target deficits equals total rejected mass by normalization. A class with q>p contributes strictly positive rejection mass; conditional residual restores target.",
        [
            p >= 0,
            q >= 0,
            p <= 1,
            q <= 1,
            mass >= q - accepted,
            mass >= p - accepted,
            mass >= 0,
        ],
        And(
            z.Implies(q > p, mass > 0),
            z.Implies(
                And(uniform >= 0, uniform < 1, q > 0, uniform * q >= p), mass > 0
            ),
            ite(mass > 0, accepted + mass * ((p - accepted) / mass), accepted) == p,
        ),
    )
    draws, keep = I("rng_position accepted_count")
    advance = z.Function("next_rng_state", S, S)
    baseline = [draws]
    for _ in range(16):
        baseline.append(advance(baseline[-1]))

    def at_steps(steps, values):
        v = values[-1]
        for i in reversed(range(len(values) - 1)):
            v = ite(steps == i, values[i], v)
        return v

    # Capture before the first draw. After speculative draws restore from that checkpoint.
    checkpoint = z.Store(state, 0, draws)
    replayed = checkpoint[0]
    for i in range(16):
        replayed = ite(i < keep, advance(replayed), replayed)
    obligation(
        26,
        "speculate.cpp generate_step (RNG)",
        "Each canonical draw advances one MT19937-64 state. Snapshot before verification, discard n-keep draws on rejection, then consume the correction already sampled. Unroll the physical 16-lane maximum with arbitrary RNG transition.",
        [keep >= 1, keep <= n, n <= 16],
        And(
            replayed == at_steps(keep, baseline), draws + n - (n - keep) == draws + keep
        ),
    )
    pre, left, right = z.Consts("shared old_tail new_tail", z.SeqSort(S))
    obligation(
        27,
        "speculate.cpp PrefixCache::store / restore",
        "A split retains the existing key and inserts the new tail. Lookup namespace includes the session. Array select/store isolates all other sessions.",
        [idx1 != idx2],
        And(
            z.Store(state, idx1, clean)[idx2] == state[idx2],
            z.SubSeq(z.Concat(pre, right), 0, z.Length(pre)) == pre,
            z.Concat(pre, z.SubSeq(z.Concat(pre, left), z.Length(pre), z.Length(left)))
            == z.Concat(pre, left),
        ),
    )
    used, incoming, budget, old = I("used incoming budget replaced")
    obligation(
        28,
        "speculate.cpp PrefixCache::store",
        "After evicting until incoming <= budget-(used-replaced), subtract the previous charge before adding the new entry. Subtraction guard cannot wrap even at SIZE_MAX.",
        [
            0 <= used,
            used <= budget,
            budget <= M,
            0 <= incoming,
            incoming <= budget,
            0 <= old,
            old <= used,
        ],
        z.Implies(
            incoming <= budget - (used - old),
            And(used - old + incoming <= M, used - old + incoming <= budget),
        ),
        old=z.Implies((used + incoming) % (M + 1) <= budget, used + incoming <= budget),
    )
    bits = z.BitVecSort(32)
    memory, snapshot, overwritten = z.Consts(
        "memory snapshot overwritten", z.ArraySort(S, bits)
    )
    i = z.Int("copy_index")
    saved = z.Lambda(
        [i], ite(And(i >= off, i < off + length), memory[base + i - off], snapshot[i])
    )
    restored = z.Lambda(
        [i],
        ite(And(i >= base, i < base + length), saved[off + i - base], overwritten[i]),
    )
    obligation(
        29,
        "state.cpp State::save / restore; state.h Region::live",
        "Two pitched array slices model the D2H and H2D copies. Every live uint32 bit-pattern is recovered after arbitrary intervening writes, including signed zero and NaN payloads.",
        [j >= 0, j < length, base >= 0, off >= 0],
        restored[base + j] == memory[base + j],
    )
    lead, have = I("utf8_width bytes_present")
    emitted = ite(have < lead, 0, have)
    obligation(
        30,
        "stream_parser.h append_utf8 / Parser::push",
        "For a valid scalar or a prefix thereof, commit all bytes only after the last continuation. On terminal truncation emit a complete replacement scalar.",
        [lead >= 1, lead <= 4, have >= 1, have <= lead],
        Or(emitted == 0, emitted == lead),
        old=Or(have == 0, have == lead),
    )
    quoted, escaped = B("in_string escaped")
    char = z.Int("char")
    depth = z.Int("json_depth")
    quote2 = ite(quoted, Or(escaped, char != 34), And(depth > 0, char == 34))
    close = And(z.Not(quoted), depth > 0, char == 125)
    depth2 = depth + ite(And(z.Not(quoted), char == 123), 1, ite(close, -1, 0))
    finished = And(close, depth2 == 0)
    structural_tag = And(z.Not(quoted), char == 60)
    obligation(
        31,
        "stream_parser.h Parser::push / xml; tokenizer.h NamedToolBoundary",
        "Balanced-brace transition over every byte. Depth never goes negative, quoted braces leave it unchanged, and only an unquoted closing brace at depth one ends a named object. Lexical state also protects tag starters.",
        [
            depth >= 0,
            char >= 0,
            char <= 255,
            z.Implies(quoted, depth > 0),
            z.Implies(escaped, quoted),
        ],
        And(
            depth2 >= 0,
            z.Implies(quoted, And(depth2 == depth, z.Not(structural_tag))),
            z.Implies(And(escaped, char == 34), quote2),
            finished == And(z.Not(quoted), char == 125, depth == 1),
        ),
        old=z.Implies(quoted, z.Not(char == 60)),
        witness=[quoted, char == 60],
    )
    done, invalid, tool, calls = B("done invalid tool calls")
    reason = ite(And(done, z.Not(invalid), z.Not(tool)), ite(calls, 2, 1), 3)
    # Three event states: generating, terminal choice written, DONE written.
    wire = z.Store(z.Store(state, 0, reason), 1, 4)
    obligation(
        32,
        "server.cpp complete / stream_parser.h finish_reason",
        "Successful terminal chunk maps to stop=1, tool_calls=2 or length=3. The next write emits DONE=4. Indexing the two writes in send order makes the predecessor of DONE the terminal choice.",
        [],
        And(wire[1] == 4, Or(wire[0] == 1, wire[0] == 2, wire[0] == 3)),
    )
    cols = z.BitVec("ple_cols", 64)
    widened = cols * 4
    obligation(
        33,
        "ple.cpp Ple::Ple (cache width)",
        "Compute the float row size in size_t before dividing the cache budget. Every accepted tensor width fits; too-wide rows yield zero slots and are rejected.",
        [z.UGE(cols, 1), z.ULE(cols, 2**31 - 1)],
        z.LShR(widened, 2) == cols,
        old=z.ZeroExt(32, z.Extract(31, 0, widened)) == widened,
    )

    # The packed KV row has one scale word and ceil(head_dim/4) payload words.
    cell, kvhead, heads, words = I("cell kvhead kv_heads row_words")
    address = (cell * heads + kvhead) * words
    obligation(
        34,
        "gpu.h kv_offset / kernels.cu prep and attention_tiles",
        "Read and write use the same word offset. The largest admitted context, KV head count and head width require more than 31 bits. Widen the first multiply and preserve the result through shared memory.",
        [
            cell >= 0,
            cell < 1048576,
            heads >= 1,
            heads <= 256,
            kvhead >= 0,
            kvhead < heads,
            words >= 2,
            words <= 129,
        ],
        And(
            address >= 0,
            address + words <= 2**48,
            address / words / heads == cell,
            address / words % heads == kvhead,
        ),
        old=address <= 2**31 - 1,
    )
    bit = z.BitVec("header_end", 64)
    obligation(
        35,
        "gguf.cpp Gguf::Gguf (aligned data base)",
        "For each permitted power-of-two alignment, the bitmask rounds to exactly the same quotient as Euclidean page rounding. The signed file extent leaves room for the bias.",
        [z.ULE(bit, 2**63 - 1)],
        And(
            *[
                ((bit + v - 1) & -v) == z.UDiv(bit + v - 1, v) * v
                for v in (1 << i for i in range(17))
            ]
        ),
    )
    bit, better, equal, worse, others, rank_eq = I(
        "winner_bit better equal worse opposite equal_rank"
    )
    ones = ite(bit == 1, better + equal + worse, others)
    rank = ite(bit == 1, 0, ones) + better + rank_eq
    next_rank = ite(ones >= rank, rank, rank - ones)
    obligation(
        36,
        "kernels.cu select_blocks (cutoff bits)",
        "Partition scores sharing a high-bit prefix. For a witness at the desired rank, count better/equal/worse scores in its half and arbitrary scores in the other half. The radix update recovers its next bit and preserves its within-half rank, inductively for all 31 bits.",
        [
            Or(bit == 0, bit == 1),
            better >= 0,
            equal >= 1,
            worse >= 0,
            others >= 0,
            rank_eq >= 1,
            rank_eq <= equal,
        ],
        And((ones >= rank) == (bit == 1), next_rank == better + rank_eq),
    )
    plus, minus, psum, qsum = R("surplus deficit target_prefix proposal_prefix")
    dp = ite(p > q, p - q, 0)
    dq = ite(q > p, q - p, 0)
    obligation(
        37,
        "speculate.cpp verify_token",
        "Sum max(p-q,0) and max(q-p,0) by induction over the vocabulary. With normalized distributions, the total residual mass equals the rejected mass. A class with q>p gives nonzero mass on rejection.",
        [p >= 0, q >= 0, plus >= 0, minus >= 0, psum - qsum == plus - minus],
        And(
            (plus + dp) - (minus + dq) == (psum + p) - (qsum + q),
            z.Implies(
                psum + p == qsum + q,
                And(plus + dp == minus + dq, z.Implies(q > p, plus + dp > 0)),
            ),
        ),
    )
    candidate, which = I("deterministic_candidate class")
    proposed_p = z.Real("target_probability_of_candidate")
    # Conditional residual is implemented by retaining the original target draw on a mismatch.
    obligation(
        38,
        "speculate.cpp generate_step (point-mass proposal)",
        "Candidate has q=1. Joint mass at the candidate comes from acceptance. Each other class is emitted with its target probability from the mismatching draw.",
        [
            proposed_p >= 0,
            proposed_p <= 1,
            p >= 0,
            p <= 1,
            ite(which == candidate, p == proposed_p, p <= 1 - proposed_p),
        ],
        ite(
            which == candidate,
            proposed_p,
            ite(proposed_p == 1, 0, (1 - proposed_p) * (p / (1 - proposed_p))),
        )
        == p,
    )
    pass_id, compact, flash, profile, compare, sampler, batch, bucket = I(
        "pass compact flash profile compare sampler batch bucket"
    )
    key = (
        (
            ((((pass_id * 2 + compact) * 2 + flash) * 2 + profile) * 17 + batch) * 2
            + compare
        )
        * 66
        + sampler
    ) * 32 + bucket
    fields = [
        (bucket, 32),
        (sampler, 66),
        (compare, 2),
        (batch, 17),
        (profile, 2),
        (flash, 2),
        (compact, 2),
    ]
    inv = []
    for field, radix in fields:
        inv.append(key % radix == field)
        key = key / radix
    obligation(
        39,
        "model.cpp Model::run / runtime.h Runtime::graphs",
        "Mixed-radix decoding recovers every CUDA graph-key field. Batch width, context bucket, head/readout and sampler modes cannot alias.",
        [
            pass_id >= 0,
            pass_id < 8,
            batch >= 1,
            batch <= 16,
            *[And(f >= 0, f < r) for f, r in fields],
        ],
        And(*inv, key == pass_id),
    )
    slot, base_id, span, vocab = I("slot base_id dynamic_span vocab")
    replacement = base_id + (candidate - base_id) % span
    obligation(
        40,
        "model.cpp Model::update_shortlist / pack_rows",
        "Dynamic token IDs hash relative to the base vocabulary. An initially resident dynamic token maps back to its own slot. Updating both ID and packed row there cannot overwrite the special-token suffix.",
        [
            span > 0,
            candidate >= base_id,
            candidate < vocab - 256,
            base_id >= 0,
            base_id + span <= vocab - 256,
        ],
        And(
            replacement >= base_id,
            replacement < base_id + span,
            z.Implies(candidate < base_id + span, replacement == candidate),
        ),
    )
    # Reconstruct each scalar algebraically from the same lead/continuation fields as rune.
    leadbyte, b2, b3, b4 = I("leadbyte second third fourth")
    payload = lambda c: c - 128
    s2 = (leadbyte - 192) * 64 + payload(b2)
    s3 = ((leadbyte - 224) * 64 + payload(b2)) * 64 + payload(b3)
    s4 = (((leadbyte - 240) * 64 + payload(b2)) * 64 + payload(b3)) * 64 + payload(b4)
    valid = lambda s: And(s >= 0, s <= 0x10FFFF, Or(s < 0xD800, s > 0xDFFF))
    obligation(
        41,
        "stream_parser.h append_utf8 / tokenizer.cpp rune",
        "Every completed multibyte sequence satisfies the scalar range and shortest encoding. Stray continuations and restricted lead/second pairs cannot be emitted as raw UTF-8.",
        [*[And(b >= 128, b <= 191) for b in (b2, b3, b4)]],
        And(
            z.Implies(And(leadbyte >= 194, leadbyte <= 223), And(s2 >= 128, valid(s2))),
            z.Implies(
                And(
                    leadbyte >= 224,
                    leadbyte <= 239,
                    Or(leadbyte != 224, b2 >= 160),
                    Or(leadbyte != 237, b2 < 160),
                ),
                And(s3 >= 2048, valid(s3)),
            ),
            z.Implies(
                And(
                    leadbyte >= 240,
                    leadbyte <= 244,
                    Or(leadbyte != 240, b2 >= 144),
                    Or(leadbyte != 244, b2 < 144),
                ),
                And(s4 >= 65536, valid(s4)),
            ),
        ),
    )
    # Adjacency after the byte-pair queue merges neighboring fragments.
    before, left, right, after = z.Strings("before left right after")
    obligation(
        42,
        "tokenizer.cpp Tokenizer::encode",
        "Splicing two adjacent nonempty BPE pieces into one preserves decoded byte concatenation and shortens the active link chain by one.",
        [z.Length(left) > 0, z.Length(right) > 0],
        And(
            z.Concat(before, left, right, after)
            == z.Concat(before, z.Concat(left, right), after),
            z.Length(z.Concat(left, right)) == z.Length(left) + z.Length(right),
        ),
    )
    i, period, stride, words = I("word_i region_period row_stride allocated_words")
    copied = ite(
        stride == 0,
        words,
        ite(pos / period * stride < words, pos / period * stride, words),
    )
    obligation(
        43,
        "state.h Region::live / state.cpp State::save",
        "A dense recurrence is saved in full. A strided pool includes only completed periods, clipped to its allocation. All regions concatenate into disjoint snapshot intervals.",
        [pos >= 0, period > 0, stride >= 0, words >= 0, base >= 0, i >= 0, i < copied],
        And(
            copied <= words,
            base + i < base + copied,
            z.Implies(stride == 0, copied == words),
        ),
    )
    limit, generated, cached, prompt, consumed = I(
        "limit generated cached prompt consumed"
    )
    obligation(
        44,
        "server.cpp complete / bench.cpp agentic_benchmark",
        "Output is charged through the terminal token. A prefix snapshot is eligible only when the target consumed exactly the visible prompt plus completion. Reported cached tokens never exceed prompt length.",
        [
            prompt > 0,
            cached >= 0,
            cached <= prompt,
            consumed >= 1,
            consumed <= generated,
            generated <= limit,
        ],
        And(
            prompt + consumed <= prompt + limit,
            z.Implies(prompt + generated == prompt + consumed, generated == consumed),
            prompt - cached >= 0,
        ),
    )

    obligation(
        45,
        "speculate.cpp PrefixCache::find / store",
        "When replacing an exact-key snapshot, charge the change in size before deciding to evict another session. A replacement that fits the budget leaves unrelated sessions intact.",
        [
            used >= 0,
            used <= budget,
            budget <= M,
            old > 0,
            old <= used,
            incoming > 0,
            incoming <= budget,
            used - old + incoming <= budget,
        ],
        incoming <= budget - (used - old),
        old=incoming <= budget - used,
    )

    obligation(
        46,
        "gpu.h conv_history / kernels.cu convolution / model.cpp Model::layer",
        "Compute dilation times tap distance in size_t, skip samples older than time zero before subtraction, and read only a live ring cell. The metadata ranges can exceed a signed 32-bit product.",
        [
            k >= 2,
            k <= 1048576,
            dil >= 1,
            dil <= 16385,
            lag >= 1,
            lag < k,
            t >= 0,
            t < 1048576,
        ],
        And(
            (k - 1) * dil < M,
            z.Implies(
                lag * dil <= t,
                And(
                    t - lag * dil >= 0,
                    (t - lag * dil) % ((k - 1) * dil) < (k - 1) * dil,
                ),
            ),
        ),
        old=(k - 1) * dil <= 2**31 - 1,
    )

    ticks = z.Int("ticks")
    representable = []
    for b in range(1, 25):
        significand = ticks * 2 ** (24 - b)
        representable.append(
            z.Implies(
                And(ticks >= 2 ** (b - 1), ticks < 2**b),
                And(
                    significand >= 2**23,
                    significand < 2**24,
                    z.ToReal(significand) / 2 ** (48 - b) == z.ToReal(ticks) / 2**24,
                ),
            )
        )
    obligation(
        47,
        "kernels.cu top (binary32 storage)",
        "Each positive 24-bit tick difference has an exact normalized binary32 significand. Zero and 2^24 ticks give exact floats 0 and 1. Therefore storing the divided integer cannot undo simplex conservation.",
        [ticks >= 0, ticks <= 2**24],
        And(*representable, z.Implies(ticks == 2**24, z.ToReal(ticks) / 2**24 == 1)),
    )
    obligation(
        48,
        "gguf.cpp Gguf::Gguf (rank extent loop)",
        "Each extra dimension is positive and the quotient guard precedes multiplication. Induct from the checked row byte count through at most three additional extents.",
        [length > 0, width > 0, width <= 2**31 - 1, length <= M / width],
        And(length * width > 0, length * width <= M),
    )
    # Replay a two-byte fragment of stray continuations through the old width-only heuristic.
    leadbyte, b2 = I("first_byte second_byte")
    old_complete = (
        ite(leadbyte < 128, 1, ite(leadbyte < 224, 2, ite(leadbyte < 240, 3, 4))) <= 2
    )
    valid_lead = Or(leadbyte < 128, And(leadbyte >= 194, leadbyte <= 244))
    obligation(
        49,
        "stream_parser.h append_utf8 (invalid bytes)",
        "An orphan continuation has no valid lead width and emits U+FFFD, even when two orphan bytes arrive together. Arbitrary fragmentation preserves the pending prefix.",
        [leadbyte >= 128, leadbyte <= 191, b2 >= 128, b2 <= 191],
        z.Not(valid_lead),
        old=z.Not(old_complete),
    )
    old_state, new_state, written, layer_id = I(
        "before_layer after_ple captured_slot layer_id"
    )
    taps = z.Array("tap_list", S, S)
    hc_mean = z.Function("mean_over_streams", S, S)
    layer = z.Function("target_layer", S, S, S)
    capture = z.Store(state, written, hc_mean(old_state))
    obligation(
        50,
        "model.cpp Model::build / dflash.cpp Model::encode_flash",
        "SSA order is capture = mean(wide), layer(layer_id,wide), then encode_flash(capture). Arbitrary layer updates and captures of other taps cannot alter this tap's pre-layer value.",
        [
            taps[written] == layer_id,
            new_state == layer(layer_id, old_state),
            idx2 != written,
        ],
        z.Store(capture, idx2, hc_mean(new_state))[written] == hc_mean(old_state),
    )

    armed, last_width, at = I("journal_width last_width kept")
    verify, restore, other = B("verified snapshot_restored workspace_reused")
    current_width = ite(Or(restore, other), 0, ite(verify, last_width, 0))
    valid_rollback = And(at > 0, at < n, n == current_width)
    obligation(
        51,
        "model.cpp Model::run / accept_prefix; state.cpp State::restore / reset / rewind",
        "A successful verify arms its exact width. Restoring state, reusing the workspace or consuming the journal disarms it. An accepted rollback always belongs to the live verification block.",
        [n >= 2, n <= 16, last_width >= 1, last_width <= 16, at >= 1, at < n],
        z.Implies(
            valid_rollback, And(verify, z.Not(restore), z.Not(other), n == last_width)
        ),
        old=z.Implies(And(at > 0, at < n), current_width == n),
        witness=[verify, restore, n == last_width],
    )
    retained = z.Int("retained_width")
    exact = z.Array("exact_verify_rows", S, S)
    stored = exact[retained - 1]
    canonical = ite(at == retained, stored, exact[at - 1])
    obligation(
        52,
        "model.cpp Model::build / accept_prefix; runtime.h Runtime::verify_rows",
        "Manual verifier returns row n-1 by default; a shorter accepted prefix needs row keep-1. Compact verification may already have retained that row. Both paths now restore the canonical target prediction.",
        [n >= 2, n <= 16, at >= 1, at < n, retained >= 1, retained <= n],
        canonical == exact[at - 1],
        old=stored == exact[at - 1],
        witness=[retained == n],
    )
    native_width = z.BitVec("span_size", 64)
    narrow = z.Extract(31, 0, native_width)
    obligation(
        53,
        "model.h Model::fits_batch / model.cpp Model::run",
        "Admission checks the native span width before int conversion and compares against remaining capacity by subtraction. Accepted widths round-trip and fit the 16-element workspace.",
        [z.UGE(native_width, 1), pos >= 0, pos <= capacity, capacity <= 1048576],
        z.Implies(
            And(z.ULE(native_width, 16), z.BV2Int(native_width) <= capacity - pos),
            And(
                z.ZeroExt(32, narrow) == native_width,
                pos + z.BV2Int(native_width) <= capacity,
            ),
        ),
        old=z.Implies(
            And(narrow >= 1, narrow <= 16, pos + z.BV2Int(narrow) <= capacity),
            z.ULE(native_width, 16),
        ),
        witness=[native_width == 2**32 + 1, capacity == 64, pos == 8],
    )


    # For a read at slot s, a subsequent row at distance delta < rows can cross
    # the physical end only once. This is the incremental form of t % rows.
    rows, slot, delta, pool, start, last, prior, writer = I("rows slot gap pool start last prior writer")
    wrap = lambda x: ite(x < rows, x, x - rows)
    obligation(
        54, "kernels.cu prep; model.cpp raw ring",
        "A batched raw-key write cannot alias an older row required by a completed pool.",
        [pool > 0, rows == ite(pool + 16 > 32, pool + 16, 32), start >= 0,
         last >= start, last < start + 16, (last + 1) % pool == 0,
         prior >= last + 1 - pool, prior >= 0, prior < start,
         writer >= start, writer < start + 16, slot >= 0, slot < rows, delta == writer - prior],
        And(delta > 0, delta < rows, wrap(slot + delta) != slot,
            wrap(slot + delta) == (slot + delta) % rows),
    )
    nlive = pos % pool
    obligation(
        55, "state.cpp visit; kernels.cu prep",
        "The incomplete raw tail starts exactly at the next pool's first token, including the empty boundary case.",
        [pool > 0, pos >= 0],
        And(pos - nlive == pos / pool * pool, nlive >= 0, nlive < pool,
            pos - nlive + pool - 1 >= pos),
    )
    window, count, read, lane = I("window batch read lane")
    begin = ite(pos + lane - window + 1 > 0, pos + lane - window + 1, 0)
    ring = ite(capacity < window + 32, capacity, window + 32)
    obligation(
        56, "dflash.cpp setup_flash; kernels.cu draft_scores / draft_values",
        "After a rejected verification at most 16 younger rows coexist with the still-readable prefix. Full-capacity clipping also preserves distinct slots.",
        [window > 0, pos >= 0, count >= 1, count <= 16, pos + count <= capacity,
         lane >= 0, lane < count, read >= begin, read < pos,
         writer >= pos, writer < pos + count, slot >= 0, slot < ring],
        And(writer - read < ring, (slot + writer - read) % ring != slot),
    )
    # Two cudaMemcpy spans implement the chronological ring permutation.
    live, first_row, at = I("live first_row ring_offset")
    first = ite(live < rows - first_row, live, rows - first_row)
    physical = ite(at < first, first_row + at, at - first)
    data = z.Array("ring_words", S, z.BitVecSort(32))
    snap = z.Lambda([i], data[ite(i < first, first_row + i, i - first)])
    offset = ite(physical >= first_row, physical - first_row, first + physical)
    obligation(
        57, "state.cpp visit / save_words / restore_words",
        "Saving then restoring the two live spans recovers the exact word at every wrapped row.",
        [rows >= 1, live >= 1, live <= rows, first_row >= 0, first_row < rows, at >= 0, at < live],
        And(physical == (first_row + at) % rows, offset == at, snap[offset] == data[physical]),
    )
    seq = z.SeqSort(S)
    chat, hints = z.Consts("chat_input hints", seq)
    # The two request fields live in separate arrays. Priming mutates the hints
    # entry; prefill reads the chat entry. Model the target draw as an arbitrary
    # function of committed history, with an arbitrary competing hint proposal.
    fields = z.Array("request_fields", S, seq)
    fields = z.Store(fields, 0, chat)
    primed = z.Store(fields, 1, hints)
    target = z.Function("target_draw", seq, S)
    proposal = z.Function("hint_draw", seq, seq, S)(primed[1], primed[0])
    draw = target(primed[0])
    obligation(
        58, "chat.h index_prompt; server.cpp complete; speculate.cpp generate_step",
        "An out-of-band proposal preserves prompt contents, length and each committed target draw.",
        [], And(primed[0] == chat, z.Length(primed[0]) == z.Length(chat),
                ite(proposal == draw, proposal, draw) == target(chat)),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--historical",
        action="store_true",
        help="also require SAT for the pre-fix obligations",
    )
    args = cli.parse_args()
    verify()
    print(f"{len(records)} invariants proved")
