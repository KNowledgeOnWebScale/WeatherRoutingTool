import os
from datetime import datetime

import numpy as np
import xarray as xr
from astropy import units as u

from WeatherRoutingTool.config import set_up_logging
from WeatherRoutingTool.constraints.constraints import (ConstraintsList, ConstraintPars, LandCrossing,
                                                        RunTestContinuousChecks, WaterDepth,
                                                        StatusCodeError, StayInTime)
from WeatherRoutingTool.utils.maps import Map

set_up_logging()

'''
    test adding of negative constraint to ConstraintsList.negativ_constraints
'''


def test_add_neg_constraint(constraint_list):
    land_crossing = LandCrossing()

    constraint_list.add_neg_constraint(land_crossing, 'continuous')
    assert len(constraint_list.negative_constraints_continuous) == 1
    assert constraint_list.neg_cont_size == 1


'''
    test elements of is_constrained for single end point on land and in sea
'''


def test_safe_endpoint_land_crossing(constraint_list):
    lat = np.array([52.7, 53.04])
    lon = np.array([4.04, 5.66])
    time = 0

    land_crossing = LandCrossing()

    is_constrained = [False for i in range(0, lat.shape[0])]
    constraint_list.add_neg_constraint(land_crossing)
    is_constrained = constraint_list.safe_endpoint(lat, lon, time, is_constrained)
    assert is_constrained[0] == 0
    assert is_constrained[1] == 1


'''
    test elements of is_constrained for investigation of crossing land
'''


def test_safe_crossing_land_crossing(constraint_list):
    lat = np.array([[52.70, 53.55], [52.76, 53.45], ])
    lon = np.array([[4.04, 5.45], [5.40, 3.72]])
    time = 0

    land_crossing = LandCrossing()

    is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(land_crossing)
    is_constrained = constraint_list.safe_crossing(lat[1, :], lon[1, :], lat[0, :], lon[0, :], time, is_constrained)
    assert is_constrained[0] == 1
    assert is_constrained[1] == 0


def test_safe_waterdepth(data_dir, constraint_list):
    lat = np.array([[51.16, 52.5], [52, 52], ])
    lon = np.array([[2.5, 2.5], [2.05, 2.5], ])
    time = 0
    depthfile = os.path.join(data_dir, 'reduced_testdata_depth.nc')
    map = Map(50, 0, 55, 5)
    waterdepth = WaterDepth("from_file", 20, map, depthfile)
    # waterdepth.plot_depth_map_from_file(depthfile, 50,0,55,5)

    is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(waterdepth)
    is_constrained = constraint_list.safe_crossing(lat[1, :], lon[1, :], lat[0, :], lon[0, :], time, is_constrained)
    assert is_constrained[0] == 1
    assert is_constrained[1] == 0


'''
    test shape of is_constrained
'''


def test_safe_crossing_shape_return(constraint_list):
    lat = np.array([[54.07, 53.55], [54.11, 53.45], ])
    lon = np.array([[4.80, 5.45], [7.43, 3.72]])
    time = 0

    land_crossing = LandCrossing()

    is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(land_crossing)
    is_constrained = constraint_list.safe_crossing_discrete(lat[1, :], lat[0, :], lon[1, :], lon[0, :], time,
                                                            is_constrained)

    assert is_constrained.shape[0] == lat.shape[1]


'''
    test results for elements of is_constrained
'''


def test_check_constraints_land_crossing(config_dir, constraint_list, isobased_algorithm):
    isobased_algorithm.routing_step.init_step(
        lats_start=np.array([52.76, 53.45]),
        lons_start=np.array([5.40, 3.72]),
        courses=np.array([99, 99]) * u.degree,
        time=None
    )
    isobased_algorithm.routing_step.update_end_step(
        lats=np.array([52.70, 53.55]),
        lons=np.array([4.04, 5.45]),
    )

    land_crossing = LandCrossing()

    # is_constrained = [False for i in range(0, lat.shape[1])]
    constraint_list.add_neg_constraint(land_crossing)
    isobased_algorithm.check_constraints(constraint_list)
    assert isobased_algorithm.routing_step.is_constrained[0] == 1
    assert isobased_algorithm.routing_step.is_constrained[1] == 0


def test_safe_crossing_continuous(constraint_list):
    test_case1 = [False, False, True, True, False, False, True, False, False, False]
    test_case2 = [False, False, True, False, False, False, False, False, True, False]
    is_constrained_test = [True, False, True, True, True]
    is_constrained_input = [False, False, False, False, False]

    weather_time_start = datetime(2023, 1, 1, 0, 0)
    weather_time_end = datetime(2023, 1, 2, 0, 0)

    # first start time is before the weather data, last one is after it, the middle one is within the timeframe
    time_start = np.array([datetime(2022, 12, 31, 23, 0),
                           datetime(2023, 1, 1, 12, 0),
                           datetime(2023, 1, 1, 12, 0),
                           datetime(2023, 1, 2, 12, 0),
                           datetime(2023, 1, 3, 0, 0)])

    test_mod1 = RunTestContinuousChecks(test_case1)
    test_mod2 = RunTestContinuousChecks(test_case2)
    stay_in_time = StayInTime()
    stay_in_time.set_time(weather_time_start, weather_time_end)
    dummy_lats = [0, 0, 0, 0, 0]

    constraint_list.add_neg_constraint(test_mod1, "continuous")
    constraint_list.add_neg_constraint(test_mod2, "continuous")
    constraint_list.add_neg_constraint(stay_in_time, "continuous")
    is_constrained = constraint_list.safe_crossing_continuous(dummy_lats, dummy_lats, dummy_lats, dummy_lats,
                                                              time_start, is_constrained_input)

    assert np.array_equal(is_constrained_test, is_constrained)


'''
    test elements of is_constrained for status error of the status values = [1, 2, 3, 2, 3, 1]
    where 3 is the the error value
'''


def test_check_crossing_status_errror(data_dir, constraint_list):
    ref_is_constrained = np.array([False, False, True, False, True, False])
    ref_lat = [1, 1, 1, 2, 2, 2]
    ref_lon = [4, 4, 4, 3, 3, 3]

    coursesfile = os.path.join(data_dir, 'CoursesRouteStatus.nc')
    statusCodeError = StatusCodeError(coursesfile)

    constraint_list.add_neg_constraint(statusCodeError, 'continuous')

    is_constrained = constraint_list.negative_constraints_continuous[0].check_crossing(ref_lat, ref_lon)

    assert np.array_equal(ref_is_constrained, is_constrained)


'''
    test StayInTime.check_crossing for the case that the start times of all route segments lie within the
    timeframe of the weather data -> no segment shall be constrained
'''


def test_check_crossing_stay_in_time_within_range():
    weather_time_start = datetime(2023, 1, 1, 0, 0)
    weather_time_end = datetime(2023, 1, 2, 0, 0)

    stay_in_time = StayInTime()
    stay_in_time.set_time(weather_time_start, weather_time_end)

    # start times of all route segments are within [weather_time_start, weather_time_end]
    time_start = np.array([datetime(2023, 1, 1, 3, 0),
                           datetime(2023, 1, 1, 12, 0),
                           datetime(2023, 1, 1, 23, 0)])
    lat_start = np.array([10., 11., 12.])
    lon_start = np.array([4., 5., 6.])
    lat_end = np.array([11., 12., 13.])
    lon_end = np.array([5., 6., 7.])

    ref_is_constrained = np.array([False, False, False])
    is_constrained = stay_in_time.check_crossing(lat_start, lon_start, lat_end, lon_end, time_start)

    assert np.array_equal(ref_is_constrained, is_constrained)


'''
    test StayInTime.check_crossing for the case that the start times of the route segments lie partly outside the
    timeframe of the weather data -> only the segments outside the timeframe shall be constrained
'''


def test_check_crossing_stay_in_time_partly_out_of_range():
    weather_time_start = datetime(2023, 1, 1, 0, 0)
    weather_time_end = datetime(2023, 1, 2, 0, 0)

    stay_in_time = StayInTime()
    stay_in_time.set_time(weather_time_start, weather_time_end)

    # first start time is before the weather data, last one is after it, the middle one is within the timeframe
    time_start = np.array([datetime(2022, 12, 31, 23, 0),
                           datetime(2023, 1, 1, 12, 0),
                           datetime(2023, 1, 3, 0, 0)])
    lat_start = np.array([10., 11., 12.])
    lon_start = np.array([4., 5., 6.])
    lat_end = np.array([11., 12., 13.])
    lon_end = np.array([5., 6., 7.])

    ref_is_constrained = np.array([True, False, True])
    is_constrained = stay_in_time.check_crossing(lat_start, lon_start, lat_end, lon_end, time_start)

    assert np.array_equal(ref_is_constrained, is_constrained)


def test_check_depth_matches_xarray_interpolation(data_dir):
    """Tests that check_depth returns the values of xarray's linear interpolation, with NaN outside the data."""
    depthfile = os.path.join(data_dir, 'reduced_testdata_depth.nc')
    waterdepth = WaterDepth("from_file", 20, Map(50, 0, 55, 5), depthfile)

    # the depth file covers 51-53°N and 2-3°E, so some of these points lie outside the data
    rng = np.random.default_rng(1)
    lat = rng.uniform(50.5, 53.5, 500)
    lon = rng.uniform(1.5, 3.5, 500)
    expected = waterdepth.depth_data["z"].interp(latitude=xr.DataArray(lat, dims="points"),
                                                 longitude=xr.DataArray(lon, dims="points"),
                                                 method="linear").to_numpy()

    depth = waterdepth.get_current_depth(lat, lon)

    assert np.isnan(expected).any() and not np.isnan(expected).all()
    np.testing.assert_allclose(depth, expected, rtol=0, atol=1e-6, equal_nan=True)


def test_check_depth_outside_widened_map():
    """Tests that points beyond the widened map get the depth from the data, and NaN only outside the data."""
    lat = np.linspace(50, 56, 61)
    lon = np.linspace(0, 8, 81)
    z = np.random.default_rng(1).uniform(-100, 10, (lat.size, lon.size))
    waterdepth = WaterDepth("skip", 20, Map(52, 3, 53, 4))
    waterdepth.depth_data = xr.Dataset({"z": (("latitude", "longitude"), z)},
                                       coords={"latitude": lat, "longitude": lon})

    # on the map, north and east of the widened map (51-54°N, 2-5°E), and outside the data
    lats = np.array([52.55, 55.03, 52.55, 57.0])
    lons = np.array([3.14, 3.14, 7.21, 3.14])
    expected = waterdepth.depth_data["z"].interp(latitude=xr.DataArray(lats, dims="points"),
                                                 longitude=xr.DataArray(lons, dims="points"),
                                                 method="linear").to_numpy()

    depth = waterdepth.get_current_depth(lats, lons)

    np.testing.assert_array_equal(np.isnan(depth), [False, False, False, True])
    np.testing.assert_allclose(depth, expected, rtol=1e-12, equal_nan=True)


def test_depth_interpolator_is_reused(data_dir):
    """Tests that the depth interpolator is built once and rebuilt only when the depth data is replaced."""
    depthfile = os.path.join(data_dir, 'reduced_testdata_depth.nc')
    waterdepth = WaterDepth("from_file", 20, Map(50, 0, 55, 5), depthfile)

    first = waterdepth.get_depth_interpolator()
    assert waterdepth.get_depth_interpolator() is first

    waterdepth.depth_data = waterdepth.depth_data.copy()
    assert waterdepth.get_depth_interpolator() is not first
