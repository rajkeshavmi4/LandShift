export type GeoJSONPolygon =
  | { type: 'Polygon'; coordinates: number[][][] }
  | { type: 'MultiPolygon'; coordinates: number[][][][] };

export interface ClassDef {
  id: number;
  key: string;
  label: string;
  color: string;
  description: string;
}

export interface AppConfig {
  aoi: {
    name: string;
    display_name: string;
    bbox_wgs84: { west: number; south: number; east: number; north: number };
    crs_metric: string;
    boundary_geojson: GeoJSONPolygon;
    query_restricted_to_aoi: boolean;
  };
  years: number[];
  season: string;
  season_label: string;
  classes: ClassDef[];
  model_version: string;
  scheme: string;
  limits: {
    min_area_ha: number;
    max_area_ha: number;
    max_vertices: number;
    default_conf_threshold: number;
    default_min_change_patch_ha: number;
    mmu_connectivity: number;
  };
  metrics_label: string;
  validation_summary: {
    mean_macro_f1_weighted: number;
    mean_miou_weighted: number;
    mean_macro_f1_unweighted: number;
    oa_2020_unweighted: number;
    oa_2025_unweighted: number;
    change_at_frozen_tau: {
      tau: number;
      unc_pct: number;
      conf_n: number;
      all_w: { precision: number; recall: number; f1: number };
      all_u: { precision: number; recall: number; f1: number };
    };
  };
  test_status: string;
  known_limitations: string[];
  attributions: string[];
  disclaimer: string;
}

export interface AreaValidationResponse {
  valid: boolean;
  area_ha: number;
  vertex_count: number;
  warnings: string[];
  normalized_geojson: GeoJSONPolygon;
}

export interface JobStatus {
  job_id: string;
  cache_key: string;
  status: 'queued' | 'running' | 'completed' | 'failed';
  progress: number;
  stage: string;
  cache_hit: boolean;
  year_a: number;
  year_b: number;
  season: string;
  model_version: string;
  confidence_threshold: number;
  min_change_patch_ha: number;
  area_ha: number;
  error_message: string | null;
}

export interface PerClassStat {
  id: number;
  key: string;
  label: string;
  color: string;
  year_a_ha: number;
  year_b_ha: number;
  gained_ha: number;
  lost_ha: number;
  net_ha: number;
}

export interface JobStats {
  job_id: string;
  cache_hit: boolean;
  area_ha: number;
  year_a: number;
  year_b: number;
  season: string;
  model_version: string;
  confidence_threshold: number;
  min_change_patch_ha: number;
  mmu_connectivity: number;
  reconciliation: {
    no_change_ha: number;
    changed_confident_ha: number;
    below_mmu_ha: number;
    uncertain_ha: number;
    nodata_ha: number;
    total_ha: number;
    changed_confident_pct: number;
    uncertain_pct: number;
    below_mmu_pct: number;
    nodata_pct: number;
  };
  per_class: PerClassStat[];
  transition_matrix_ha: number[][];
  top_transitions: {
    from_key: string;
    from_label: string;
    to_key: string;
    to_label: string;
    area_ha: number;
  }[];
  imagery_meta: {
    year_a: { date_start: string; date_end: string; s2_scene_count: number; dw_scene_count: number; n_obs_median: number };
    year_b: { date_start: string; date_end: string; s2_scene_count: number; dw_scene_count: number; n_obs_median: number };
  };
  metrics_label: string;
  known_limitations: string[];
  attributions: string[];
  disclaimer: string;
}

export type CompareMode = 'rgb' | 'class';
export interface OverlayState {
  change: boolean;
  uncertain: boolean;
  belowMmu: boolean;
  confidence: boolean;
}
