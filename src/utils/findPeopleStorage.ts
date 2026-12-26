import type { FindPerson } from './findPeopleEngine';

const FIND_PEOPLE_STORAGE_KEY = 'facenest_find_people_v1';

export function loadSavedFindPeople(): FindPerson[] {
  try {
    const raw = localStorage.getItem(FIND_PEOPLE_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (p): p is FindPerson =>
        Boolean(p && typeof p.id === 'string' && typeof p.name === 'string' && Array.isArray(p.references))
    );
  } catch {
    return [];
  }
}

export function saveFindPeople(people: FindPerson[]): void {
  try {
    localStorage.setItem(FIND_PEOPLE_STORAGE_KEY, JSON.stringify(people));
  } catch {
    // Quota fallback: strip cropDataUrl previews and keep embeddings so learned people persist.
    try {
      const compact = people.map((p) => ({
        ...p,
        references: p.references.map((r) => ({ ...r, cropDataUrl: undefined })),
      }));
      localStorage.setItem(FIND_PEOPLE_STORAGE_KEY, JSON.stringify(compact));
    } catch {
      // ignore if storage unavailable
    }
  }
}

export function clearSavedFindPeople(): void {
  try {
    localStorage.removeItem(FIND_PEOPLE_STORAGE_KEY);
  } catch {
    // ignore
  }
}
