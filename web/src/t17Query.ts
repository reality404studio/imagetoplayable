import type { LoadedScene } from './sceneLoader';
import type { ReasoningMaskKey, SceneObject, T17QueryResult } from './types';

export interface T17Preset {
  id: string;
  label: string;
  query: string;
}

export const T17_PRESETS: readonly T17Preset[] = [
  {
    id: 'owner_identity',
    label: 'Owner Identity',
    query: 'Show all objects related to the identity of the detective',
  },
  {
    id: 'hidden_key',
    label: 'Hidden Key / Evidence',
    query: 'Highlight surfaces where a key or evidence could be hidden',
  },
  {
    id: 'pickup_one_hand',
    label: 'Objects I Can Carry',
    query: 'Select all objects that the player could carry in one hand',
  },
  {
    id: 'crawl_under',
    label: 'Crawl Under',
    query: 'Where could someone crawl under or inspect underneath?',
  },
  {
    id: 'seatable_surfaces',
    label: 'Seatable Surfaces',
    query: 'Find all seatable surfaces to sit down',
  },
  {
    id: 'flat_placement',
    label: 'Flat Placement',
    query: 'Highlight flat surfaces for placing items',
  },
];

interface IntentRule {
  reasoningKey: ReasoningMaskKey;
  keywords: string[];
  extraObjectIds?: string[];
}

const INTENT_RULES: IntentRule[] = [
  {
    reasoningKey: 'owner_identity',
    keywords: ['identity', 'owner', 'who', 'license', 'certificate', 'detective', 'name', 'portrait', 'diploma', 'photo'],
    extraObjectIds: ['prop_03', 'prop_10'],
  },
  {
    reasoningKey: 'hidden_key',
    keywords: ['hidden', 'hide', 'key', 'evidence', 'secret', 'conceal', 'stash', 'pocket', 'drawer', 'clue'],
  },
  {
    reasoningKey: 'pickup_one_hand',
    keywords: ['carry', 'pickup', 'pick up', 'grab', 'hold', 'one hand', 'portable', 'take', 'inventory', 'item'],
  },
  {
    reasoningKey: 'crawl_under',
    keywords: ['crawl', 'under', 'underneath', 'beneath', 'below'],
  },
  {
    reasoningKey: 'seatable_surfaces',
    keywords: ['sit', 'seat', 'seatable', 'chair', 'sofa', 'couch', 'rest'],
  },
  {
    reasoningKey: 'flat_placement',
    keywords: ['flat', 'place', 'put', 'surface', 'table', 'set down'],
  },
  {
    reasoningKey: 'walkable_floor',
    keywords: ['walk', 'floor', 'walkable', 'path', 'move', 'nav'],
  },
];

export function runSemanticQuery(loaded: LoadedScene, rawQuery: string): T17QueryResult {
  const query = rawQuery.trim();
  const q = query.toLowerCase();

  if (!q) {
    return {
      query: '',
      reasoningKey: null,
      matchedObjects: [],
      furnBitmask: 0,
      propBitmask: 0,
      summary: 'Cleared semantic query highlight.',
    };
  }

  // 1. Check intent rules -> Reasoning Mask + affordance match
  let bestRule: IntentRule | null = null;
  let bestScore = 0;

  for (const rule of INTENT_RULES) {
    let score = 0;
    for (const kw of rule.keywords) {
      if (q.includes(kw)) {
        score += kw.includes(' ') ? 3 : 2;
      }
    }
    if (score > bestScore) {
      bestScore = score;
      bestRule = rule;
    }
  }

  const matchedMap = new Map<string, SceneObject>();
  const tokens = q
    .replace(/[^a-z0-9\s_'-]/g, ' ')
    .split(/\s+/)
    .filter((tok) => tok.length >= 3 && !STOP_WORDS.has(tok));

  // If intent rule matched, include all objects having that affordance
  if (bestRule) {
    for (const obj of loaded.scene.objects) {
      if (obj.affordances.includes(bestRule.reasoningKey)) {
        matchedMap.set(obj.object_id, obj);
      }
    }
    if (bestRule.extraObjectIds && q.includes('identity')) {
      for (const id of bestRule.extraObjectIds) {
        const obj = loaded.objectById.get(id);
        if (obj) matchedMap.set(obj.object_id, obj);
      }
    }
  }

  // 2. Also perform lexical matching against display_name, object_id, category, clue_id, referring_matches
  for (const obj of loaded.scene.objects) {
    const haystack = [
      obj.object_id,
      obj.display_name,
      obj.category,
      obj.group,
      obj.clue_id ?? '',
      ...obj.affordances,
      ...obj.referring_matches.map((r) => r.name.replace(/_/g, ' ')),
    ]
      .join(' ')
      .toLowerCase();

    for (const tok of tokens) {
      if (haystack.includes(tok)) {
        // Avoid over-broad "detective" matching Detective Desk when asking specifically about detective identity
        if (bestRule?.reasoningKey === 'owner_identity' && tok === 'detective' && obj.object_id === 'furn_02') {
          continue;
        }
        matchedMap.set(obj.object_id, obj);
        break;
      }
    }
  }

  const matchedObjects = Array.from(matchedMap.values());
  let furnBitmask = 0;
  let propBitmask = 0;
  for (const obj of matchedObjects) {
    if (obj.group === 'furniture') {
      furnBitmask |= 1 << obj.raw_instance_id;
    } else {
      propBitmask |= 1 << obj.raw_instance_id;
    }
  }

  const reasoningKey = bestRule ? bestRule.reasoningKey : null;
  const parts: string[] = [];
  if (reasoningKey) parts.push(`Mask: ${reasoningKey}`);
  parts.push(`${matchedObjects.length} object${matchedObjects.length === 1 ? '' : 's'} matched`);

  return {
    query,
    reasoningKey,
    matchedObjects,
    furnBitmask,
    propBitmask,
    summary: parts.join(' • '),
  };
}

const STOP_WORDS = new Set([
  'the',
  'and',
  'for',
  'that',
  'with',
  'all',
  'can',
  'could',
  'where',
  'show',
  'find',
  'select',
  'highlight',
  'objects',
  'object',
  'related',
  'player',
  'someone',
  'surfaces',
  'surface',
]);
