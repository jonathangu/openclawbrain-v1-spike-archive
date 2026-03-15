import { describe, it, expect, afterEach } from "vitest";
import { DatabaseSync } from "node:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BrainStore } from "../../src/brain/store.js";
import { runBrainMigrations } from "../../src/brain/migration.js";
import type { BrainNode, BrainEdge, Episode } from "../../src/brain/types.js";

const tempDirs: string[] = [];

function createTestStore(): { store: BrainStore; db: DatabaseSync } {
  const dir = mkdtempSync(join(tmpdir(), "brain-store-test-"));
  tempDirs.push(dir);
  const db = new DatabaseSync(join(dir, "test.db"));
  db.exec("PRAGMA journal_mode = WAL");
  db.exec("PRAGMA foreign_keys = ON");
  runBrainMigrations(db);
  return { store: new BrainStore(db), db };
}

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

function makeNode(id: string): BrainNode {
  return {
    id, kind: "chunk", content: `content of ${id}`,
    embedding: new Float32Array([0.1, 0.2, 0.3]),
    sourceUri: "test.md", trust: "scanner", tags: ["test"],
    tokenCount: 50, metadata: { key: "value" },
    createdAt: Date.now(), updatedAt: Date.now(),
  };
}

function makeEdge(source: string, target: string): BrainEdge {
  return {
    source, target, kind: "learned", weight: 0.7, prior: 0.5,
    metadata: { relation: "precedes" },
    decayedAt: Date.now(), createdAt: Date.now(),
  };
}

describe("BrainStore", () => {
  describe("nodes", () => {
    it("round-trips a node with embedding", () => {
      const { store } = createTestStore();
      const node = makeNode("bn_test1");
      store.insertNode(node);

      const retrieved = store.getNode("bn_test1");
      expect(retrieved).not.toBeNull();
      expect(retrieved!.id).toBe("bn_test1");
      expect(retrieved!.kind).toBe("chunk");
      expect(retrieved!.content).toBe("content of bn_test1");
      expect(retrieved!.trust).toBe("scanner");
      expect(retrieved!.tags).toEqual(["test"]);
      expect(retrieved!.tokenCount).toBe(50);
      expect(retrieved!.metadata).toEqual({ key: "value" });

      // Embedding round-trip
      expect(retrieved!.embedding).not.toBeNull();
      expect(retrieved!.embedding!.length).toBe(3);
      expect(retrieved!.embedding![0]).toBeCloseTo(0.1);
      expect(retrieved!.embedding![1]).toBeCloseTo(0.2);
      expect(retrieved!.embedding![2]).toBeCloseTo(0.3);
    });

    it("returns null for missing node", () => {
      const { store } = createTestStore();
      expect(store.getNode("nonexistent")).toBeNull();
    });

    it("getAllNodes returns all inserted nodes", () => {
      const { store } = createTestStore();
      store.insertNode(makeNode("a"));
      store.insertNode(makeNode("b"));
      store.insertNode(makeNode("c"));
      expect(store.getAllNodes().length).toBe(3);
    });

    it("deleteNode removes node and its edges", () => {
      const { store } = createTestStore();
      store.insertNode(makeNode("a"));
      store.insertNode(makeNode("b"));
      store.insertEdge(makeEdge("a", "b"));

      store.deleteNode("a");
      expect(store.getNode("a")).toBeNull();
      expect(store.getOutgoingEdges("a").length).toBe(0);
    });
  });

  describe("edges", () => {
    it("round-trips an edge with metadata", () => {
      const { store } = createTestStore();
      store.insertNode(makeNode("a"));
      store.insertNode(makeNode("b"));
      store.insertEdge(makeEdge("a", "b"));

      const edges = store.getOutgoingEdges("a");
      expect(edges.length).toBe(1);
      expect(edges[0].source).toBe("a");
      expect(edges[0].target).toBe("b");
      expect(edges[0].weight).toBeCloseTo(0.7);
      expect(edges[0].prior).toBeCloseTo(0.5);
      expect(edges[0].metadata).toEqual({ relation: "precedes" });
    });

    it("decayAllWeights applies decay formula", () => {
      const { store } = createTestStore();
      store.insertNode(makeNode("a"));
      store.insertNode(makeNode("b"));
      store.insertEdge({ ...makeEdge("a", "b"), weight: 2.0, prior: 0.5 });

      store.decayAllWeights(0.5);

      const edges = store.getOutgoingEdges("a");
      // 2.0 * 0.5 + 0.5 * 0.5 = 1.25
      expect(edges[0].weight).toBeCloseTo(1.25);
    });
  });

  describe("episodes", () => {
    it("round-trips an episode", () => {
      const { store } = createTestStore();
      const episode: Episode = {
        id: "be_test1", conversationId: 1, queryText: "test query",
        queryEmbedding: new Float32Array([1, 0]),
        trajectory: [{ stateSnapshot: { currentNodeId: null, hopCount: 0, budgetRemaining: 1000, visitedCount: 0, firedCount: 0 }, candidates: [], chosenAction: { type: "stop" }, chosenActionProbability: 1.0, stopProbability: 1.0 }],
        firedNodes: ["a", "b"], vetoedNodes: ["c"],
        contextChars: 500, reward: 0.8, rewardSource: "self",
        packVersion: 1, createdAt: Date.now(),
      };
      store.insertEpisode(episode);

      const retrieved = store.getEpisode("be_test1");
      expect(retrieved).not.toBeNull();
      expect(retrieved!.queryText).toBe("test query");
      expect(retrieved!.firedNodes).toEqual(["a", "b"]);
      expect(retrieved!.vetoedNodes).toEqual(["c"]);
      expect(retrieved!.reward).toBeCloseTo(0.8);
      expect(retrieved!.rewardSource).toBe("self");
      expect(retrieved!.trajectory.length).toBe(1);
    });

    it("getEpisodesForUpdate returns episodes with reward but not yet updated", () => {
      const { store } = createTestStore();
      const base: Episode = {
        id: "ep1", conversationId: null, queryText: "", queryEmbedding: null,
        trajectory: [], firedNodes: [], vetoedNodes: [],
        contextChars: 0, reward: 0.5, rewardSource: "self",
        packVersion: null, createdAt: Date.now(),
      };
      store.insertEpisode(base);
      store.insertEpisode({ ...base, id: "ep2", reward: null, rewardSource: null });

      const forUpdate = store.getEpisodesForUpdate(10);
      expect(forUpdate.length).toBe(1);
      expect(forUpdate[0].id).toBe("ep1");
    });
  });

  describe("labels", () => {
    it("insertLabel creates and returns a label", () => {
      const { store } = createTestStore();
      const label = store.insertLabel({
        episodeId: "ep1", source: "human", value: 1.0, reason: "user confirmed",
      });
      expect(label.id).toMatch(/^bl_/);
      expect(label.source).toBe("human");
      expect(label.value).toBe(1.0);
      expect(label.applied).toBe(false);
    });

    it("getPendingLabels returns unapplied labels", () => {
      const { store } = createTestStore();
      store.insertLabel({ episodeId: "ep1", source: "human", value: 1.0 });
      store.insertLabel({ episodeId: "ep2", source: "teacher", value: -0.5 });

      const pending = store.getPendingLabels();
      expect(pending.length).toBe(2);

      store.markLabelApplied(pending[0].id);
      expect(store.getPendingLabels().length).toBe(1);
    });
  });

  describe("packs", () => {
    it("insertPack and promotePack", () => {
      const { store } = createTestStore();
      const pack = store.insertPack({ nodeCount: 10, edgeCount: 20, healthJson: "{}" });
      expect(pack.version).toBeGreaterThan(0);
      expect(pack.promotedAt).toBeNull();

      expect(store.getCurrentPack()).toBeNull(); // Not promoted yet

      store.promotePack(pack.version);
      const current = store.getCurrentPack();
      expect(current).not.toBeNull();
      expect(current!.version).toBe(pack.version);
      expect(current!.promotedAt).not.toBeNull();
    });

    it("rollbackPack marks pack as rolled back", () => {
      const { store } = createTestStore();
      const pack = store.insertPack({ nodeCount: 10, edgeCount: 20, healthJson: "{}" });
      store.promotePack(pack.version);
      store.rollbackPack(pack.version);

      expect(store.getCurrentPack()).toBeNull(); // Rolled back → no current pack
    });
  });

  describe("traces", () => {
    it("round-trips a trace", () => {
      const { store } = createTestStore();
      const trace = {
        id: "bt_test1", episodeId: "ep1", packVersion: 1,
        queryText: "test query",
        seedScores: [{ nodeId: "a", score: 0.9 }],
        trajectory: [], firedNodes: ["a"], vetoedNodes: [],
        contextChars: 200, footer: "Brain · 1 seed · 1 hop",
        createdAt: Date.now(),
      };
      store.insertTrace(trace);

      const retrieved = store.getTrace("bt_test1");
      expect(retrieved).not.toBeNull();
      expect(retrieved!.queryText).toBe("test query");
      expect(retrieved!.seedScores.length).toBe(1);
      expect(retrieved!.footer).toBe("Brain · 1 seed · 1 hop");
    });
  });

  describe("training state", () => {
    it("get/set key-value pairs", () => {
      const { store } = createTestStore();
      expect(store.getTrainingState("baseline")).toBeNull();

      store.setTrainingState("baseline", 0.42);
      expect(store.getTrainingState("baseline")).toBe("0.42");

      store.setTrainingState("baseline", 0.55);
      expect(store.getTrainingState("baseline")).toBe("0.55");
    });
  });
});
