// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Property-based and compile-time exhaustive hashing invariants for `op_store` digests.
//!
//! Verifies 16-byte `ViewId`/`OperationId` canonicalization (map, `head_ids` dedup/order,
//! and `commit_predecessors` permutation invariance), parent/predecessor order sensitivity,
//! length-prefix and presence-tag collision resistance, `encode_reverse_hex` round-trips,
//! and compile-time exhaustive field sensitivity across all 7 `op_store.proto` structs.

use std::{collections::HashMap, hash::Hash};

use cc_common::op_store::{
    CommitPredecessors, Operation, OperationMetadata, RefTarget, RefTargetTerm, RemoteRef, View,
};
use proptest::collection::{btree_map, hash_map, vec};
use proptest::{option::of as opt, prelude::*};
use rand::{SeedableRng as _, rngs::StdRng, seq::SliceRandom as _};

use super::{encode_reverse_hex, hash_operation, hash_view};

fn arb_bytes() -> impl Strategy<Value = Vec<u8>> {
    vec(any::<u8>(), 0..=24)
}
fn arb_str() -> impl Strategy<Value = String> {
    vec(any::<char>(), 0..=16).prop_map(|cs| cs.into_iter().collect())
}
fn term(commit_id: Vec<u8>) -> RefTargetTerm {
    RefTargetTerm { commit_id }
}

prop_compose! {
    fn arb_ref_target()(r in vec(arb_bytes(), 0..=3), a in vec(arb_bytes(), 0..=3)) -> RefTarget {
        RefTarget { removes: r.into_iter().map(term).collect(), adds: a.into_iter().map(term).collect() }
    }
}
prop_compose! {
    fn arb_view()(
        head_ids in vec(arb_bytes(), 0..=5), wc_commit_ids in hash_map(arb_str(), arb_bytes(), 0..=4),
        local_bookmarks in hash_map(arb_str(), arb_ref_target(), 0..=4),
        remote_bookmarks in hash_map(arb_str(), (opt(arb_ref_target()), any::<bool>()).prop_map(|(target, is_tracked)| RemoteRef { target, is_tracked }), 0..=4),
    ) -> View { View { head_ids, wc_commit_ids, local_bookmarks, remote_bookmarks } }
}
prop_compose! {
    fn arb_metadata()(
        start_time_millis in any::<i64>(), end_time_millis in any::<i64>(), description in arb_str(),
        is_snapshot in any::<bool>(), workspace_name in opt(arb_str()), hostname in arb_str(),
        username in arb_str(), attributes in hash_map(arb_str(), arb_str(), 0..=4),
    ) -> OperationMetadata {
        OperationMetadata { start_time_millis, end_time_millis, description, is_snapshot, workspace_name, hostname, username, attributes }
    }
}
prop_compose! {
    fn arb_operation()(
        view_id in arb_bytes(), parents in vec(arb_bytes(), 0..=4), metadata in opt(arb_metadata()),
        preds in btree_map(arb_bytes(), vec(arb_bytes(), 0..=3), 0..=4), commit_predecessors_set in any::<bool>(),
    ) -> Operation {
        Operation {
            view_id, parents, metadata, commit_predecessors_set,
            commit_predecessors: preds.into_iter().map(|(commit_id, predecessor_ids)| CommitPredecessors { commit_id, predecessor_ids }).collect(),
        }
    }
}

fn shuffle_map<K: Eq + Hash, V>(map: HashMap<K, V>, rng: &mut StdRng) -> HashMap<K, V> {
    let mut entries: Vec<_> = map.into_iter().collect();
    entries.shuffle(rng);
    entries.into_iter().collect()
}
fn op_meta(f: impl FnOnce(&mut OperationMetadata)) -> Operation {
    let mut m = OperationMetadata::default();
    f(&mut m);
    Operation {
        metadata: Some(m),
        ..Default::default()
    }
}
fn view_local(target: RefTarget) -> View {
    let mut v = View::default();
    v.local_bookmarks.insert("b".into(), target);
    v
}
fn rename<V>(m: &mut HashMap<String, V>, old: &str, new: &str) {
    let v = m.remove(old).unwrap();
    m.insert(new.into(), v);
}
fn assert_muts<T: Clone>(base: &T, h: fn(&T) -> Result<Vec<u8>, String>, muts: &[fn(&mut T)]) {
    let orig = h(base).unwrap();
    for (i, f) in muts.iter().enumerate() {
        let mut m = base.clone();
        f(&mut m);
        assert_ne!(h(&m).unwrap(), orig, "mutation #{i} must change digest");
    }
}

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::default() })]

    #[test]
    fn prop_hash_view_permutation_and_dedup_invariance(
        view in arb_view(), seed in any::<u64>(), extra_dup_indices in vec(any::<usize>(), 0..=4),
    ) {
        let mut mutated = view.clone();
        if !mutated.head_ids.is_empty() {
            let n = mutated.head_ids.len();
            for idx in extra_dup_indices { mutated.head_ids.push(mutated.head_ids[idx % n].clone()); }
        }
        let mut rng = StdRng::seed_from_u64(seed);
        mutated.head_ids.shuffle(&mut rng);
        mutated.wc_commit_ids = shuffle_map(mutated.wc_commit_ids, &mut rng);
        mutated.local_bookmarks = shuffle_map(mutated.local_bookmarks, &mut rng);
        mutated.remote_bookmarks = shuffle_map(mutated.remote_bookmarks, &mut rng);

        let base = hash_view(&view).expect("hash_view");
        prop_assert_eq!(base.len(), cc_common::VIEW_ID_LENGTH);
        prop_assert_eq!(hash_view(&mutated).expect("permuted"), base);
    }

    #[test]
    fn prop_hash_operation_permutation_and_order_sensitivity(op in arb_operation(), seed in any::<u64>()) {
        let mut mutated = op.clone();
        let mut rng = StdRng::seed_from_u64(seed);
        mutated.commit_predecessors.shuffle(&mut rng);
        if let Some(m) = &mut mutated.metadata {
            m.attributes = shuffle_map(std::mem::take(&mut m.attributes), &mut rng);
        }
        let base = hash_operation(&op).expect("hash_operation");
        prop_assert_eq!(base.len(), cc_common::OPERATION_ID_LENGTH);
        prop_assert_eq!(hash_operation(&mutated).expect("permuted"), base.clone());

        if op.parents.len() >= 2 && op.parents[0] != op.parents[1] {
            let mut s = op.clone();
            s.parents.swap(0, 1);
            prop_assert_ne!(hash_operation(&s).expect("swapped parents"), base.clone());
        }
        if let Some(i) = op.commit_predecessors.iter().position(|p| {
            p.predecessor_ids.len() >= 2 && p.predecessor_ids[0] != p.predecessor_ids[1]
        }) {
            let mut s = op.clone();
            s.commit_predecessors[i].predecessor_ids.swap(0, 1);
            prop_assert_ne!(hash_operation(&s).expect("swapped preds"), base);
        }
    }

    #[test]
    fn prop_length_prefix_and_ref_target_collision_resistance(
        a in arb_bytes(), b in vec(any::<u8>(), 1..=8), c in arb_bytes(),
        sa in arb_str(),
        sb in vec(any::<char>(), 1..=8).prop_map(|cs| cs.into_iter().collect::<String>()),
        sc in arb_str(),
    ) {
        let (ab, bc) = ([a.as_slice(), b.as_slice()].concat(), [b.as_slice(), c.as_slice()].concat());
        let (sab, sbc) = (format!("{sa}{sb}"), format!("{sb}{sc}"));
        for (x, y) in [
            (Operation { parents: vec![ab.clone(), c.clone()], ..Default::default() }, Operation { parents: vec![a.clone(), bc.clone()], ..Default::default() }),
            (op_meta(|m| { m.description = sab.clone(); m.hostname = sc.clone(); }), op_meta(|m| { m.description = sa.clone(); m.hostname = sbc.clone(); })),
            (op_meta(|m| { m.hostname = sab.clone(); m.username = sc.clone(); }), op_meta(|m| { m.hostname = sa.clone(); m.username = sbc.clone(); })),
            (op_meta(|m| { m.attributes.insert(sab.clone(), sc.clone()); }), op_meta(|m| { m.attributes.insert(sa.clone(), sbc.clone()); })),
        ] { prop_assert_ne!(hash_operation(&x).unwrap(), hash_operation(&y).unwrap()); }
        for (x, y) in [
            (View { wc_commit_ids: HashMap::from([(sab, sc.into_bytes())]), ..Default::default() }, View { wc_commit_ids: HashMap::from([(sa, sbc.into_bytes())]), ..Default::default() }),
            (view_local(RefTarget { removes: vec![term(ab), term(c)], adds: vec![] }), view_local(RefTarget { removes: vec![term(a), term(bc)], adds: vec![] })),
            (view_local(RefTarget { removes: vec![term(b.clone())], adds: vec![] }), view_local(RefTarget { removes: vec![], adds: vec![term(b)] })),
        ] { prop_assert_ne!(hash_view(&x).unwrap(), hash_view(&y).unwrap()); }
    }

    #[test]
    fn prop_encode_reverse_hex_round_trips_with_jj_lib(data in vec(any::<u8>(), 0..=64)) {
        let encoded = encode_reverse_hex(&data);
        prop_assert_eq!(encoded.len(), data.len() * 2);
        prop_assert!(encoded.bytes().all(|b| (b'k'..=b'z').contains(&b)));
        prop_assert_eq!(jj_lib::hex_util::decode_reverse_hex(encoded.as_bytes()), Some(data));
    }
}

#[test]
fn test_hash_view_exhaustive_field_sensitivity() {
    let rt = |r: u8, a: u8| RefTarget {
        removes: vec![term(vec![r])],
        adds: vec![term(vec![a])],
    };
    let rr = |target, is_tracked| RemoteRef { target, is_tracked };
    let base = View {
        head_ids: vec![vec![1]],
        wc_commit_ids: HashMap::from([("d".into(), vec![2])]),
        local_bookmarks: HashMap::from([("m".into(), rt(3, 4))]),
        remote_bookmarks: HashMap::from([
            ("r@o".into(), rr(Some(rt(5, 6)), true)),
            ("n@o".into(), rr(None, true)),
        ]),
    };
    // Compile-time exhaustive destructuring of all View-side proto structs (no `..` wildcards).
    let View {
        head_ids: _,
        wc_commit_ids: _,
        local_bookmarks: lb,
        remote_bookmarks: rb,
    } = &base;
    let RefTarget { removes, adds: _ } = &lb["m"];
    let RefTargetTerm { commit_id: _ } = &removes[0];
    let RemoteRef {
        target: _,
        is_tracked: _,
    } = &rb["r@o"];

    fn rem(v: &mut View) -> &mut RemoteRef {
        v.remote_bookmarks.get_mut("r@o").unwrap()
    }
    let muts: &[fn(&mut View)] = &[
        |v| v.head_ids.push(vec![9]),
        |v| v.wc_commit_ids.get_mut("d").unwrap().push(9),
        |v| rename(&mut v.local_bookmarks, "m", "x"),
        |v| v.local_bookmarks.get_mut("m").unwrap().removes[0].commit_id = vec![9],
        |v| v.local_bookmarks.get_mut("m").unwrap().adds[0].commit_id = vec![9],
        |v| rename(&mut v.remote_bookmarks, "r@o", "x@o"),
        |v| rem(v).is_tracked = false,
        |v| v.remote_bookmarks.get_mut("n@o").unwrap().target = Some(RefTarget::default()),
        |v| rem(v).target.as_mut().unwrap().removes[0].commit_id = vec![9],
        |v| rem(v).target.as_mut().unwrap().adds[0].commit_id = vec![9],
    ];
    assert_muts(&base, hash_view, muts);
}

#[test]
fn test_hash_operation_exhaustive_field_sensitivity() {
    let base = Operation {
        view_id: vec![1],
        parents: vec![vec![2]],
        metadata: Some(OperationMetadata {
            start_time_millis: 100,
            end_time_millis: 200,
            description: "desc".into(),
            is_snapshot: false,
            workspace_name: Some("ws".into()),
            hostname: "host".into(),
            username: "user".into(),
            attributes: HashMap::from([("k".into(), "v".into())]),
        }),
        commit_predecessors: vec![CommitPredecessors {
            commit_id: vec![3],
            predecessor_ids: vec![vec![4]],
        }],
        commit_predecessors_set: true,
    };
    // Compile-time exhaustive destructuring of all Operation-side proto structs (no `..` wildcards).
    let Operation {
        view_id: _,
        parents: _,
        metadata,
        commit_predecessors: cp,
        commit_predecessors_set: _,
    } = &base;
    let OperationMetadata {
        start_time_millis: _,
        end_time_millis: _,
        description: _,
        is_snapshot: _,
        workspace_name: _,
        hostname: _,
        username: _,
        attributes: _,
    } = metadata.as_ref().unwrap();
    let CommitPredecessors {
        commit_id: _,
        predecessor_ids: _,
    } = &cp[0];

    fn meta(o: &mut Operation) -> &mut OperationMetadata {
        o.metadata.as_mut().unwrap()
    }
    let muts: &[fn(&mut Operation)] = &[
        |o| o.view_id = vec![9],
        |o| o.parents.push(vec![9]),
        |o| meta(o).start_time_millis = 101,
        |o| meta(o).end_time_millis = 201,
        |o| meta(o).description = "other".into(),
        |o| meta(o).is_snapshot = true,
        |o| meta(o).workspace_name = Some("ws2".into()),
        |o| meta(o).hostname = "host2".into(),
        |o| meta(o).username = "user2".into(),
        |o| meta(o).attributes.get_mut("k").unwrap().push('2'),
        |o| o.commit_predecessors_set = false,
        |o| o.commit_predecessors[0].commit_id = vec![9],
        |o| o.commit_predecessors[0].predecessor_ids[0] = vec![9],
    ];
    assert_muts(&base, hash_operation, muts);

    // Explicit presence-tag boundary pairs.
    let ho = |o: &Operation| hash_operation(o).unwrap();
    let ws_empty = op_meta(|m| m.workspace_name = Some(String::new()));
    let preds_set_empty = Operation {
        commit_predecessors_set: true,
        ..Default::default()
    };
    assert_ne!(ho(&Operation::default()), ho(&op_meta(|_| {})));
    assert_ne!(ho(&op_meta(|_| {})), ho(&ws_empty));
    assert_ne!(
        ho(&ws_empty),
        ho(&op_meta(|m| m.workspace_name = Some("ws".into())))
    );
    assert_ne!(ho(&Operation::default()), ho(&preds_set_empty));
}
