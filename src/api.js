export const API_ENDPOINTS = {
  problems: '/api/problems',
  state: '/api/state',
  interview: '/api/interview',
  learningPaths: '/api/learning-paths',
  papers: '/api/papers',
  posts: '/api/posts',
  postConfig: '/api/posts/config',
};

export const LOCAL_STATE_KEYS = [
  'theme',
  'session',
  'favorites',
  'mastered',
  'likes',
  'bookmarks',
  'posts',
  'learningProgress',
  'problemDrafts',
  'recentRuns',
];

export function createDefaultLocalState() {
  return {
    theme: 'system',
    session: null,
    favorites: [],
    mastered: [],
    likes: [],
    bookmarks: [],
    posts: [],
    learningProgress: {},
    problemDrafts: {},
    recentRuns: {},
  };
}

export function mergeLocalState(state) {
  return { ...createDefaultLocalState(), ...(state ?? {}) };
}

export async function requestJson(path, { fetchImpl = fetch, options } = {}) {
  const response = await fetchImpl(path, options);
  if (!response.ok) {
    const body = typeof response.text === 'function' ? await response.text() : '';
    const detail = [response.status, response.statusText, body].filter(Boolean).join(' ');
    throw new Error(`${path} failed: ${detail}`);
  }
  return response.json();
}

export async function loadInitialData({ fetchImpl = fetch } = {}) {
  const [problems, state, interview, learningPaths, papers, posts, postConfig] = await Promise.all(
    Object.values(API_ENDPOINTS).map((path) => requestJson(path, { fetchImpl })),
  );

  return {
    problems,
    state: mergeLocalState(state),
    interview,
    learningPaths,
    papers,
    posts,
    postConfig,
  };
}

export async function saveLocalState(state, { fetchImpl = fetch } = {}) {
  return mergeLocalState(
    await requestJson(API_ENDPOINTS.state, {
      fetchImpl,
      options: {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(mergeLocalState(state)),
      },
    }),
  );
}
