/**
 * Extended CC0 1.0 Public Domain music library for FaceNest Studio.
 *
 * Combines:
 * - All 40 existing Studio MP3 tracks (`ROYALTY_FREE_TRACKS`) — now loaded lazily
 *   on demand (removed from SW precache).
 * - 60 additional original CC0 1.0 synthesized instrumentals — rendered strictly
 *   on demand into playable WAV audio blobs ONLY when the user previews or selects them.
 *   Zero upfront downloads, zero broken external links, zero copyright ambiguity.
 */
import {
  ROYALTY_FREE_TRACKS,
  loadRoyaltyFreeTrackAsFile,
  type RoyaltyFreeTrack,
  type TrackCategory,
} from './royaltyFreeTracks';
import { publicAssetUrl } from '../utils/assetUrl';

export interface MusicLibraryTrack extends RoyaltyFreeTrack {
  sourceKind: 'studio-mp3' | 'synth-cc0';
  bpm: number;
  credit: string;
  /** Synthesis parameters (only for sourceKind === 'synth-cc0'). */
  synth?: {
    rootHz: number;
    chordRatios: number[][];
    wave: 'sine' | 'triangle';
    tempoHz: number;
    padMix: number;
  };
}

const CC0_NAME = 'CC0 1.0 (Public Domain)';
const CC0_URL = 'https://creativecommons.org/publicdomain/zero/1.0/';
const SYNTH_CREDIT = 'FaceNest Open Audio (CC0 1.0)';
const SYNTH_NOTE =
  'Original CC0 1.0 procedural instrumental generated on demand on your device — free for personal and commercial use, no attribution required.';

const SYNTH_DEFS: Array<[string, string, TrackCategory, string, string[], number, number, number[][], 'sine' | 'triangle', number, number]> = [
  ['linen_curtains', 'Linen Curtains', 'Calm', 'Soft drifting morning chords', ['calm', 'morning', 'soft', 'window'], 20, 261.63, [[1, 1.25, 1.5], [0.89, 1.12, 1.33], [1.12, 1.33, 1.68], [1, 1.2, 1.5]], 'sine', 0.45, 0.55],
  ['tea_steam_waltz', 'Tea Steam Waltz', 'Calm', 'Slow gentle chime arpeggio', ['calm', 'tea', 'waltz', 'cozy'], 18, 293.66, [[1, 1.2, 1.5], [0.75, 1, 1.25], [0.89, 1.12, 1.33], [1, 1.25, 1.5]], 'sine', 0.65, 0.4],
  ['paper_boat_drift', 'Paper Boat Drift', 'Calm', 'Floating river ambience', ['calm', 'water', 'river', 'peaceful'], 20, 220.0, [[1, 1.2, 1.5], [1.33, 1.5, 2], [1.12, 1.33, 1.68], [1, 1.25, 1.5]], 'sine', 0.35, 0.65],
  ['quiet_library_keys', 'Quiet Library Keys', 'Calm', 'Minimal felt-style tones', ['calm', 'piano', 'study', 'quiet'], 18, 246.94, [[1, 1.25, 1.5], [0.84, 1, 1.25], [0.75, 0.94, 1.12], [1, 1.25, 1.5]], 'triangle', 0.55, 0.35],
  ['dawn_courtyard', 'Dawn Courtyard', 'Calm', 'Airy open fifths at sunrise', ['calm', 'sunrise', 'dawn', 'open'], 20, 196.0, [[1, 1.5, 2], [1.12, 1.5, 1.68], [0.89, 1.33, 1.5], [1, 1.5, 2]], 'sine', 0.3, 0.7],
  ['cloud_atlas_pad', 'Cloud Atlas Pad', 'Calm', 'Weightless sky shimmer', ['calm', 'sky', 'clouds', 'pad'], 22, 174.61, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.25, 1.5, 1.88], [1, 1.25, 1.5]], 'sine', 0.25, 0.75],
  ['soft_cedar_rain', 'Soft Cedar Rain', 'Calm', 'Warm muted rainy loop', ['calm', 'rain', 'cozy', 'forest'], 18, 233.08, [[1, 1.2, 1.5], [0.89, 1.12, 1.33], [0.75, 1, 1.2], [0.89, 1.12, 1.33]], 'sine', 0.5, 0.5],
  ['silver_lake_echo', 'Silver Lake Echo', 'Calm', 'Slow reflective chimes', ['calm', 'lake', 'echo', 'nature'], 20, 329.63, [[1, 1.2, 1.5], [0.75, 1, 1.2], [0.89, 1.12, 1.33], [1, 1.5, 2]], 'sine', 0.4, 0.5],
  ['fern_garden_rest', 'Fern Garden Rest', 'Calm', 'Peaceful botanical pad', ['calm', 'garden', 'green', 'relax'], 18, 277.18, [[1, 1.25, 1.5], [1.12, 1.33, 1.5], [0.89, 1.12, 1.33], [1, 1.25, 1.5]], 'sine', 0.45, 0.6],
  ['whispering_pines', 'Whispering Pines', 'Calm', 'Sparse woodland notes', ['calm', 'forest', 'trees', 'slow'], 20, 185.0, [[1, 1.5, 2], [1.2, 1.5, 1.8], [0.89, 1.33, 1.68], [1, 1.5, 2]], 'sine', 0.3, 0.7],

  ['hearth_evening', 'Hearth Evening', 'Warm', 'Glowing acoustic-like pulse', ['warm', 'home', 'evening', 'cozy'], 18, 261.63, [[1, 1.25, 1.5], [0.75, 1, 1.25], [0.89, 1.12, 1.33], [1, 1.25, 1.5]], 'triangle', 0.85, 0.35],
  ['grandma_quilt', 'Grandma Quilt', 'Warm', 'Nostalgic family melody', ['warm', 'family', 'memories', 'nostalgia'], 20, 293.66, [[1, 1.25, 1.5], [0.89, 1.12, 1.5], [0.75, 1, 1.25], [1, 1.25, 1.5]], 'triangle', 0.75, 0.4],
  ['honey_toast_sunday', 'Honey Toast Sunday', 'Warm', 'Light cheerful breakfast groove', ['warm', 'sunday', 'morning', 'happy'], 16, 329.63, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [0.75, 1, 1.25], [0.89, 1.12, 1.33]], 'triangle', 1.1, 0.3],
  ['porch_swing_lullaby', 'Porch Swing Lullaby', 'Warm', 'Gentle rocking triplet motif', ['warm', 'baby', 'lullaby', 'family'], 20, 246.94, [[1, 1.25, 1.5], [0.89, 1.12, 1.33], [0.75, 1, 1.25], [1, 1.25, 1.5]], 'sine', 0.7, 0.5],
  ['sepia_album', 'Sepia Album', 'Warm', 'Tender vintage family theme', ['warm', 'album', 'archive', 'wedding'], 20, 220.0, [[1, 1.2, 1.5], [0.89, 1.12, 1.33], [1.12, 1.33, 1.68], [1, 1.25, 1.5]], 'sine', 0.6, 0.55],
  ['lantern_veranda', 'Lantern Veranda', 'Warm', 'Warm evening plucked loop', ['warm', 'evening', 'lights', 'summer'], 18, 277.18, [[1, 1.25, 1.5], [1.33, 1.5, 2], [0.89, 1.12, 1.5], [1, 1.25, 1.5]], 'triangle', 0.9, 0.35],
  ['scrapbook_promise', 'Scrapbook Promise', 'Warm', 'Heartfelt keepsake chords', ['warm', 'love', 'anniversary', 'wedding'], 20, 261.63, [[1, 1.25, 1.5], [0.84, 1, 1.25], [0.75, 1, 1.25], [0.89, 1.12, 1.33]], 'sine', 0.65, 0.55],
  ['fireplace_tea', 'Fireplace Tea', 'Warm', 'Soft intimate low keys', ['warm', 'winter', 'cozy', 'home'], 18, 196.0, [[1, 1.25, 1.5], [0.89, 1.12, 1.33], [0.75, 1, 1.25], [1, 1.25, 1.5]], 'triangle', 0.7, 0.45],
  ['olive_grove_walk', 'Olive Grove Walk', 'Warm', 'Sunny mellow plucked steps', ['warm', 'walk', 'travel', 'calm'], 16, 293.66, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.33, 1.68, 2], [1, 1.25, 1.5]], 'triangle', 1.0, 0.35],
  ['golden_locket', 'Golden Locket', 'Warm', 'Delicate heirloom chime', ['warm', 'heirloom', 'tribute', 'gentle'], 18, 349.23, [[1, 1.25, 1.5], [0.75, 1, 1.25], [0.89, 1.12, 1.33], [1, 1.25, 1.5]], 'sine', 0.75, 0.45],

  ['boardwalk_bounce', 'Boardwalk Bounce', 'Upbeat', 'Sunny rhythmic beach pulse', ['upbeat', 'beach', 'summer', 'fun'], 16, 329.63, [[1, 1.25, 1.5], [1.33, 1.68, 2], [1.12, 1.33, 1.68], [1.5, 1.88, 2.25]], 'triangle', 1.7, 0.2],
  ['window_seat_joy', 'Window Seat Joy', 'Upbeat', 'Bright traveling pluck loop', ['upbeat', 'travel', 'trip', 'flight'], 16, 293.66, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.33, 1.68, 2], [1.12, 1.5, 1.68]], 'triangle', 1.6, 0.22],
  ['lemonade_stand', 'Lemonade Stand', 'Upbeat', 'Playful cheerful arpeggio', ['upbeat', 'kids', 'happy', 'bright'], 16, 392.0, [[1, 1.25, 1.5], [0.75, 1, 1.25], [1.12, 1.33, 1.68], [1, 1.25, 1.5]], 'triangle', 1.8, 0.2],
  ['road_sign_rhythm', 'Road Sign Rhythm', 'Upbeat', 'Forward-moving roadtrip beat', ['upbeat', 'roadtrip', 'car', 'drive'], 16, 261.63, [[1, 1.25, 1.5], [0.89, 1.12, 1.33], [1.33, 1.68, 2], [1.12, 1.33, 1.68]], 'triangle', 1.65, 0.22],
  ['bright_morning_run', 'Bright Morning Run', 'Upbeat', 'Light energetic pulse', ['upbeat', 'fitness', 'energy', 'day'], 16, 349.23, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.25, 1.5, 1.88], [1.5, 1.88, 2.25]], 'triangle', 1.9, 0.18],
  ['picnic_meadow', 'Picnic Meadow', 'Upbeat', 'Bouncy friendly major loop', ['upbeat', 'picnic', 'friends', 'park'], 16, 293.66, [[1, 1.25, 1.5], [1.33, 1.68, 2], [0.89, 1.12, 1.33], [1.12, 1.33, 1.68]], 'triangle', 1.55, 0.24],
  ['campus_morning', 'Campus Morning', 'Upbeat', 'Crisp optimistic chords', ['upbeat', 'graduation', 'friends', 'fresh'], 16, 311.13, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [0.75, 1, 1.25], [1, 1.25, 1.5]], 'triangle', 1.5, 0.25],
  ['coast_highway', 'Coast Highway', 'Upbeat', 'Open-top sunny cruise', ['upbeat', 'ocean', 'travel', 'cruise'], 16, 261.63, [[1, 1.25, 1.5], [1.5, 1.88, 2.25], [1.33, 1.68, 2], [1.12, 1.33, 1.68]], 'triangle', 1.65, 0.2],
  ['spark_daylight', 'Spark Daylight', 'Upbeat', 'Crisp joyful reel opener', ['upbeat', 'highlight', 'reel', 'joy'], 16, 369.99, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.33, 1.68, 2], [1, 1.25, 1.5]], 'triangle', 1.75, 0.2],
  ['market_stroll', 'Market Stroll', 'Upbeat', 'Lively weekend city walk', ['upbeat', 'city', 'weekend', 'walk'], 16, 329.63, [[1, 1.25, 1.5], [0.89, 1.12, 1.33], [1.12, 1.33, 1.68], [1, 1.25, 1.5]], 'triangle', 1.6, 0.22],

  ['horizon_voyage', 'Horizon Voyage', 'Cinematic', 'Sweeping low drone & swell', ['cinematic', 'epic', 'travel', 'story'], 22, 146.83, [[1, 1.5, 2], [1.12, 1.5, 1.68], [0.89, 1.33, 1.5], [1, 1.5, 2]], 'sine', 0.4, 0.72],
  ['glacier_vista', 'Glacier Vista', 'Cinematic', 'Expansive crisp high shimmer', ['cinematic', 'mountains', 'snow', 'wide'], 22, 164.81, [[1, 1.2, 1.5], [1.33, 1.5, 2], [1.12, 1.5, 1.68], [1, 1.5, 2]], 'sine', 0.32, 0.75],
  ['starlight_documentary', 'Starlight Documentary', 'Cinematic', 'Deep reflective storytelling bed', ['cinematic', 'documentary', 'night', 'stars'], 22, 130.81, [[1, 1.2, 1.5], [0.89, 1.12, 1.5], [0.75, 1, 1.2], [0.89, 1.33, 1.5]], 'sine', 0.38, 0.7],
  ['monsoon_overlook', 'Monsoon Overlook', 'Cinematic', 'Dramatic rolling swells', ['cinematic', 'rain', 'drama', 'nature'], 20, 155.56, [[1, 1.2, 1.5], [1.12, 1.33, 1.68], [0.89, 1.12, 1.33], [1, 1.5, 2]], 'sine', 0.45, 0.68],
  ['canyon_sunset', 'Canyon Sunset', 'Cinematic', 'Warm wide desert horizon', ['cinematic', 'sunset', 'desert', 'epic'], 22, 174.61, [[1, 1.25, 1.5], [0.89, 1.33, 1.5], [1.12, 1.5, 1.68], [1, 1.25, 1.5]], 'sine', 0.42, 0.66],
  ['northern_ferry', 'Northern Ferry', 'Cinematic', 'Steady moody ocean pulse', ['cinematic', 'ocean', 'journey', 'moody'], 20, 138.59, [[1, 1.2, 1.5], [1.33, 1.68, 2], [1.12, 1.33, 1.68], [1, 1.2, 1.5]], 'triangle', 0.6, 0.55],
  ['cathedral_beam', 'Cathedral Beam', 'Cinematic', 'Reverent slow harmonic rise', ['cinematic', 'architecture', 'calm', 'grand'], 22, 146.83, [[1, 1.25, 1.5], [1.33, 1.5, 2], [0.89, 1.12, 1.5], [1, 1.25, 1.5]], 'sine', 0.28, 0.8],
  ['desert_caravan', 'Desert Caravan', 'Cinematic', 'Hypnotic traveling pulse', ['cinematic', 'journey', 'road', 'wide'], 20, 164.81, [[1, 1.5, 2], [1.19, 1.5, 1.78], [0.89, 1.33, 1.5], [1, 1.5, 2]], 'triangle', 0.72, 0.52],
  ['alpine_pass', 'Alpine Pass', 'Cinematic', 'Open-sky mountain montage', ['cinematic', 'alps', 'hike', 'scenic'], 20, 196.0, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.33, 1.68, 2], [1, 1.5, 2]], 'sine', 0.5, 0.64],
  ['lighthouse_watch', 'Lighthouse Watch', 'Cinematic', 'Calm coastal twilight theme', ['cinematic', 'coast', 'evening', 'story'], 22, 185.0, [[1, 1.2, 1.5], [0.75, 1, 1.2], [0.89, 1.12, 1.5], [1, 1.2, 1.5]], 'sine', 0.36, 0.7],

  ['kodachrome_82', 'Kodachrome 82', 'Retro', 'Warm nostalgic film loop', ['retro', 'film', 'vintage', '80s'], 16, 220.0, [[1, 1.25, 1.5], [0.89, 1.12, 1.33], [1.12, 1.33, 1.68], [0.75, 1, 1.25]], 'triangle', 1.15, 0.38],
  ['boombox_sunset', 'Boombox Sunset', 'Retro', 'Glowing synth throwback', ['retro', 'synth', 'sunset', 'tape'], 16, 246.94, [[1, 1.2, 1.5], [0.89, 1.12, 1.33], [1.33, 1.68, 2], [1.12, 1.33, 1.68]], 'triangle', 1.35, 0.32],
  ['arcade_glow', 'Arcade Glow', 'Retro', 'Playful classic arpeggio', ['retro', 'arcade', 'synth', 'fun'], 16, 261.63, [[1, 1.25, 1.5], [1.33, 1.68, 2], [1.5, 1.88, 2.25], [1.12, 1.33, 1.68]], 'triangle', 1.85, 0.2],
  ['velvet_cassette', 'Velvet Cassette', 'Retro', 'Mellow dusty tape chords', ['retro', 'lofi', 'cassette', 'chill'], 18, 196.0, [[1, 1.2, 1.5], [0.89, 1.12, 1.33], [0.75, 1, 1.2], [1, 1.2, 1.5]], 'sine', 0.9, 0.48],
  ['super8_holiday', 'Super8 Holiday', 'Retro', 'Sunny nostalgic vacation reel', ['retro', 'super8', 'holiday', 'vintage'], 18, 293.66, [[1, 1.25, 1.5], [0.75, 1, 1.25], [0.89, 1.12, 1.33], [1, 1.25, 1.5]], 'triangle', 1.25, 0.36],
  ['neon_boulevard', 'Neon Boulevard', 'Retro', 'Steady night-drive synth', ['retro', 'neon', 'night', 'city'], 16, 207.65, [[1, 1.2, 1.5], [1.12, 1.33, 1.68], [0.89, 1.12, 1.33], [1, 1.2, 1.5]], 'triangle', 1.45, 0.3],
  ['polaroid_drawer', 'Polaroid Drawer', 'Retro', 'Wistful old-photo shimmer', ['retro', 'polaroid', 'memories', 'soft'], 18, 233.08, [[1, 1.25, 1.5], [0.84, 1, 1.25], [0.75, 1, 1.25], [1, 1.25, 1.5]], 'sine', 0.8, 0.5],
  ['analog_postcard', 'Analog Postcard', 'Retro', 'Warm lo-fi keys loop', ['retro', 'lofi', 'postcard', 'keys'], 16, 261.63, [[1, 1.2, 1.5], [1.12, 1.33, 1.68], [0.89, 1.12, 1.33], [0.75, 1, 1.2]], 'triangle', 1.05, 0.4],
  ['vinyl_corner', 'Vinyl Corner', 'Retro', 'Warm late-night crackle vibe', ['retro', 'vinyl', 'night', 'lofi'], 18, 220.0, [[1, 1.2, 1.5], [0.75, 1, 1.2], [0.89, 1.12, 1.33], [1, 1.25, 1.5]], 'sine', 0.85, 0.45],
  ['disco_polaroid', 'Disco Polaroid', 'Retro', 'Upbeat throwback groove', ['retro', 'dance', 'party', 'groove'], 16, 293.66, [[1, 1.25, 1.5], [1.33, 1.68, 2], [1.5, 1.88, 2.25], [1.33, 1.68, 2]], 'triangle', 1.75, 0.22],

  ['confetti_bells', 'Confetti Bells', 'Celebration', 'Sparkling party chimes', ['celebration', 'party', 'confetti', 'joy'], 16, 392.0, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.33, 1.68, 2], [1.5, 1.88, 2.25]], 'triangle', 1.85, 0.22],
  ['cake_candles', 'Cake Candles', 'Celebration', 'Sweet birthday chime loop', ['celebration', 'birthday', 'cake', 'family'], 16, 329.63, [[1, 1.25, 1.5], [1.33, 1.68, 2], [1.12, 1.33, 1.68], [1, 1.25, 1.5]], 'triangle', 1.55, 0.28],
  ['diwali_spark', 'Diwali Spark', 'Celebration', 'Festive bright triple bells', ['celebration', 'festival', 'lights', 'diwali'], 16, 349.23, [[1, 1.25, 1.5], [1.19, 1.5, 1.78], [1.33, 1.68, 2], [1, 1.25, 1.5]], 'triangle', 1.8, 0.2],
  ['wedding_toast', 'Wedding Toast', 'Celebration', 'Joyful shimmering fanfare', ['celebration', 'wedding', 'toast', 'happy'], 18, 293.66, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.33, 1.68, 2], [1.5, 1.88, 2.25]], 'sine', 1.2, 0.42],
  ['new_year_chime', 'New Year Chime', 'Celebration', 'Uplifting midnight countdown', ['celebration', 'newyear', 'midnight', 'sparkle'], 18, 329.63, [[1, 1.25, 1.5], [1.5, 1.88, 2.25], [1.33, 1.68, 2], [1, 1.25, 1.5]], 'triangle', 1.65, 0.3],
  ['graduation_march', 'Graduation March', 'Celebration', 'Proud uplifting progression', ['celebration', 'graduation', 'milestone', 'proud'], 18, 261.63, [[1, 1.25, 1.5], [1.33, 1.68, 2], [1.5, 1.88, 2.25], [1, 1.25, 1.5]], 'triangle', 1.45, 0.34],
  ['baby_shower_bells', 'Baby Shower Bells', 'Celebration', 'Delicate joyful chimes', ['celebration', 'baby', 'shower', 'sweet'], 16, 392.0, [[1, 1.25, 1.5], [0.75, 1, 1.25], [1.12, 1.33, 1.68], [1, 1.25, 1.5]], 'sine', 1.35, 0.38],
  ['anniversary_waltz', 'Anniversary Waltz', 'Celebration', 'Graceful celebratory triple', ['celebration', 'anniversary', 'love', 'dance'], 18, 277.18, [[1, 1.25, 1.5], [0.89, 1.12, 1.33], [1.33, 1.68, 2], [1, 1.25, 1.5]], 'sine', 1.15, 0.42],
  ['summer_fair_loop', 'Summer Fair Loop', 'Celebration', 'Cheerful carnival bounce', ['celebration', 'fair', 'summer', 'fun'], 16, 349.23, [[1, 1.25, 1.5], [1.12, 1.33, 1.68], [1.5, 1.88, 2.25], [1.33, 1.68, 2]], 'triangle', 1.9, 0.2],
  ['reunion_chorus', 'Reunion Chorus', 'Celebration', 'Warm lively gathering loop', ['celebration', 'reunion', 'family', 'friends'], 18, 293.66, [[1, 1.25, 1.5], [1.33, 1.68, 2], [1.12, 1.33, 1.68], [1, 1.25, 1.5]], 'triangle', 1.5, 0.3],
];

export const EXTENDED_SYNTH_TRACKS: MusicLibraryTrack[] = SYNTH_DEFS.map(
  ([id, title, category, mood, tags, durationSeconds, rootHz, chordRatios, wave, tempoHz, padMix]) => ({
    id: `cc0_synth_${id}`,
    title,
    category,
    mood,
    tags,
    durationSeconds,
    assetPath: '',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: SYNTH_NOTE,
    sourceKind: 'synth-cc0',
    bpm: Math.round(tempoHz * 60),
    credit: SYNTH_CREDIT,
    synth: { rootHz, chordRatios, wave, tempoHz, padMix },
  })
);

export const ALL_MUSIC_TRACKS: MusicLibraryTrack[] = [
  ...ROYALTY_FREE_TRACKS.map((t) => ({
    ...t,
    sourceKind: 'studio-mp3' as const,
    bpm: t.category === 'Calm' ? 72 : t.category === 'Warm' ? 88 : t.category === 'Upbeat' ? 116 : t.category === 'Cinematic' ? 80 : t.category === 'Retro' ? 98 : 120,
    credit: 'FaceNest Studio Library (CC0 1.0)',
  })),
  ...EXTENDED_SYNTH_TRACKS,
];

export type TrackSourceFilter = 'all' | 'studio-mp3' | 'synth-cc0';

export function filterAllMusicTracks(
  query: string,
  category: 'All' | TrackCategory = 'All',
  sourceFilter: TrackSourceFilter = 'all'
): MusicLibraryTrack[] {
  const q = query.trim().toLowerCase();
  return ALL_MUSIC_TRACKS.filter((t) => {
    if (category !== 'All' && t.category !== category) return false;
    if (sourceFilter !== 'all' && t.sourceKind !== sourceFilter) return false;
    if (!q) return true;
    return (
      t.title.toLowerCase().includes(q) ||
      t.mood.toLowerCase().includes(q) ||
      t.category.toLowerCase().includes(q) ||
      t.credit.toLowerCase().includes(q) ||
      t.licenseName.toLowerCase().includes(q) ||
      t.tags.some((tag) => tag.toLowerCase().includes(q))
    );
  });
}

function encodeMonoWav(samples: Float32Array, sampleRate: number): Blob {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);
  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };
  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, 'data');
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

function oscSample(wave: 'sine' | 'triangle', phase: number): number {
  const s = Math.sin(phase);
  if (wave === 'sine') return s;
  return (2 / Math.PI) * Math.asin(s);
}

/**
 * Generates a real playable CC0 WAV Blob strictly on demand for procedural tracks.
 * Cached in memory by track ID so repeated preview/use stays instant without re-rendering.
 */
const synthBlobCache = new Map<string, Blob>();

export function synthesizeTrackWavBlob(track: MusicLibraryTrack, sampleRate = 22050): Blob {
  const cached = synthBlobCache.get(track.id);
  if (cached) return cached;
  const cfg = track.synth;
  if (!cfg) throw new Error(`Track "${track.title}" does not have synthesis parameters.`);

  const totalSamples = Math.max(sampleRate, Math.floor(track.durationSeconds * sampleRate));
  const out = new Float32Array(totalSamples);
  const chordLenSec = track.durationSeconds / cfg.chordRatios.length;

  for (let i = 0; i < totalSamples; i++) {
    const t = i / sampleRate;
    const chordIdx = Math.min(
      cfg.chordRatios.length - 1,
      Math.floor(t / chordLenSec)
    );
    const localT = t - chordIdx * chordLenSec;
    const chord = cfg.chordRatios[chordIdx];

    // Smooth pad envelope
    const padEnv =
      Math.min(1, localT / 0.25) *
      Math.min(1, Math.max(0, (chordLenSec - localT) / 0.35));
    let pad = 0;
    for (let c = 0; c < chord.length; c++) {
      const hz = cfg.rootHz * chord[c];
      pad += Math.sin(2 * Math.PI * hz * t) / chord.length;
    }

    // Arpeggio / gentle pluck
    const stepDur = 1 / Math.max(0.25, cfg.tempoHz);
    const stepIdx = Math.floor(t / stepDur);
    const stepT = t - stepIdx * stepDur;
    const noteRatio = chord[stepIdx % chord.length];
    const noteHz = cfg.rootHz * noteRatio * 2;
    const pluckEnv = Math.exp(-stepT * 4.5) * Math.min(1, stepT / 0.015);
    const pluck = oscSample(cfg.wave, 2 * Math.PI * noteHz * t) * pluckEnv;

    // Gentle master fade-in/out for seamless looping
    const masterEnv =
      Math.min(1, t / 0.3) * Math.min(1, Math.max(0, (track.durationSeconds - t) / 0.4));

    out[i] =
      (pad * padEnv * cfg.padMix * 0.45 + pluck * (1 - cfg.padMix * 0.45) * 0.38) *
      masterEnv;
  }

  const blob = encodeMonoWav(out, sampleRate);
  synthBlobCache.set(track.id, blob);
  return blob;
}

export async function loadAnyMusicTrackAsFile(track: MusicLibraryTrack): Promise<File> {
  if (track.sourceKind === 'studio-mp3') {
    return loadRoyaltyFreeTrackAsFile(track);
  }
  const wav = synthesizeTrackWavBlob(track);
  return new File([wav], `${track.id}.wav`, { type: 'audio/wav' });
}

export function getMusicTrackPreviewUrl(track: MusicLibraryTrack): { url: string; revoke: boolean } {
  if (track.sourceKind === 'studio-mp3') {
    return { url: publicAssetUrl(track.assetPath), revoke: false };
  }
  const blob = synthesizeTrackWavBlob(track);
  return { url: URL.createObjectURL(blob), revoke: true };
}
