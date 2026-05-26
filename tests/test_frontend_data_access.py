import subprocess
import textwrap
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class FrontendDataAccessTest(unittest.TestCase):
    def run_node(self, script):
        result = subprocess.run(
            ["node", "--input-type=module", "-e", textwrap.dedent(script)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"node script failed\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        return result

    def test_initial_data_loader_fetches_existing_api_endpoints(self):
        script = r'''
            import assert from "node:assert/strict";
            import { loadInitialData } from "./src/api.js";

            const calls = [];
            const payloads = {
              "/api/problems": { count: 1, problems: [{ slug: "vit-patch" }] },
              "/api/state": { favorites: ["vit-patch"] },
              "/api/interview": { categories: [] },
              "/api/learning-paths": { learningPaths: [] },
              "/api/papers": { papers: [] },
              "/api/posts": { posts: [] },
              "/api/posts/config": { config: { discussionMode: "OPEN" } },
            };
            const fetchImpl = async (url) => {
              calls.push(url);
              assert.ok(Object.hasOwn(payloads, url), `unexpected endpoint ${url}`);
              return { ok: true, json: async () => payloads[url] };
            };

            const data = await loadInitialData({ fetchImpl });

            assert.deepEqual(calls, [
              "/api/problems",
              "/api/state",
              "/api/interview",
              "/api/learning-paths",
              "/api/papers",
              "/api/posts",
              "/api/posts/config",
            ]);
            assert.equal(data.problems.count, 1);
            assert.equal(data.state.favorites[0], "vit-patch");
            assert.equal(data.postConfig.config.discussionMode, "OPEN");
        '''
        self.run_node(script)

    def test_api_errors_are_visible_and_state_payload_preserves_local_keys(self):
        script = r'''
            import assert from "node:assert/strict";
            import { LOCAL_STATE_KEYS, createDefaultLocalState, mergeLocalState, requestJson, saveLocalState } from "./src/api.js";

            await assert.rejects(
              () => requestJson("/api/problems", { fetchImpl: async () => ({ ok: false, status: 503, statusText: "Down", text: async () => "offline" }) }),
              /\/api\/problems failed: 503 Down offline/,
            );

            assert.deepEqual(LOCAL_STATE_KEYS, [
              "theme",
              "session",
              "favorites",
              "mastered",
              "likes",
              "bookmarks",
              "posts",
              "learningProgress",
              "problemDrafts",
              "recentRuns",
            ]);

            const merged = mergeLocalState({ favorites: ["vit-patch"], problemDrafts: { "vit-patch": "code" } });
            assert.equal(merged.theme, "system");
            assert.deepEqual(merged.favorites, ["vit-patch"]);
            assert.deepEqual(merged.mastered, []);
            assert.equal(merged.problemDrafts["vit-patch"], "code");

            let posted;
            const saved = await saveLocalState({ ...createDefaultLocalState(), likes: ["post-1"] }, {
              fetchImpl: async (url, options) => {
                assert.equal(url, "/api/state");
                assert.equal(options.method, "POST");
                assert.equal(options.headers["Content-Type"], "application/json");
                posted = JSON.parse(options.body);
                return { ok: true, json: async () => ({ ...posted, saved: true }) };
              },
            });

            for (const key of LOCAL_STATE_KEYS) assert.ok(Object.hasOwn(posted, key), `missing ${key}`);
            assert.deepEqual(posted.likes, ["post-1"]);
            assert.equal(saved.saved, true);
        '''
        self.run_node(script)


if __name__ == "__main__":
    unittest.main()
