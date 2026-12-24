# Display more informative error messages
# https://www.tutorialexample.com/fix-pyqt-gui-application-crashed-while-no-error-message-displayed-a-beginner-guide-pyqt-tutorial/
import gc
import os
import signal
import warnings
import logging
import sys
from collections import defaultdict
from functools import partial
from typing import Dict, List, Optional, Tuple, Union

import napari
import numpy as np
import pandas as pd
from PyQt5 import QtWidgets
from PyQt5.QtCore import Qt, QSignalBlocker, QTimer
from backports.cached_property import cached_property
from matplotlib import pyplot as plt
from napari.utils.notifications import show_info, show_warning
from numpy.linalg import LinAlgError
from tqdm.auto import tqdm
from PyQt5.QtWidgets import QApplication, QProgressDialog
from wbfm.gui.utils.utils_gui_matplot import PlotQWidget
from wbfm.utils.external.custom_errors import NoBehaviorAnnotationsError
from wbfm.utils.general.postures.centerline_classes import WormFullVideoPosture
from wbfm.utils.general.utils_behavior_annotation import BehaviorCodes
from wbfm.utils.general.utils_paper import channel_mode_requires_two_channels, trace_mode_label
from wbfm.utils.visualization.napari_from_project_data_class import image_layer_names, raw_channel_names
from wbfm.utils.external.utils_neuron_names import int2name_neuron
from wbfm.gui.utils.utils_gui import ScrollablePanel, zoom_using_layer_in_viewer, change_viewer_time_point, \
    zoom_using_viewer, add_fps_printer, on_close, NeuronNameEditor
from wbfm.utils.external.utils_pandas import build_tracks_from_dataframe, correlate_columns
from wbfm.utils.external.custom_errors import NoNeuronsError
from wbfm.utils.projects.finished_project_data import ProjectData
from wbfm.utils.projects.utils_project_status import (available_trace_table, check_traces_and_segmentation_sanity,
                                                     trace_neuron_names, trace_tables_share_neuron_ids)
import time
from pathlib import Path
from wbfm.utils.general.utils_custom_timeseries import (
    load_custom_timeseries_csvs,
    resample_timeseries_to_target_length,
    get_custom_timeseries_path,
)

# cgitb.enable(format='text')


def _values_of_labels(layer, value_of_neuron: dict) -> pd.Series:
    """
    One value for each label (neuron and time point) in a layer with neuron names, from one value per neuron

    Labels of other neurons are nan
    """
    labels = layer.features['automatic_label']
    names = {label: int2name_neuron(label, ignore_error=True) for label in labels.unique()}
    return labels.map({label: value_of_neuron[name] for label, name in names.items() if name in value_of_neuron})


def _trace_explorer_modes(project):
    """Return selectable neurons per channel mode, the initial mode and the measurements."""
    table = available_trace_table(project)
    if table is None:
        return {}, None, []

    red, green = (trace_neuron_names(project, mode) for mode in ('red', 'green'))
    if not (red or green):
        return {'SignalDFoF': trace_neuron_names(project, 'SignalDFoF')}, 'SignalDFoF', ['stored']
    if green and (project.is_single_channel or not red):
        channels = dict.fromkeys(['green', 'df_over_f_50', 'df_over_f_20'], green)
        default = 'df_over_f_50' if project.is_single_channel else 'green'
    elif red and not green:
        channels, default = {'red': red}, 'red'
    else:
        shared = trace_neuron_names(project, 'ratio')
        linear = trace_neuron_names(project, 'linear_model')
        channels = {'green': green, 'red': red, 'ratio': shared, 'inverted_ratio': shared, 'linear_model': linear,
                    'df_over_f_20': green, 'dr_over_r_20': shared, 'inverted_dr_over_r_20': shared}
        channels = {mode: names for mode, names in channels.items() if names}
        default = 'ratio' if shared else 'green'
    measurements = _trace_measurements(project, default, channels[default])
    return channels, default, measurements


def _trace_measurements(project, channel, names):
    if channel == 'SignalDFoF':
        return ['stored']
    if channel == 'linear_model':
        return ['integration']  # The regression always predicts fluorescence.
    tables = [available_trace_table(project, channel)]
    if channel_mode_requires_two_channels(channel):
        tables.append(project.red_traces)
    measurements = ['integration']
    for measurement, fields in [('z', ('z', 'z_dlc')), ('volume', ('area', 'volume'))]:
        if all(any((name, field) in table for field in fields) for table in tables for name in names):
            measurements.append(measurement)
    return measurements


class NapariTraceExplorer(QtWidgets.QWidget):

    subplot_is_initialized = False
    tracklet_lines = None
    trace_line = None
    reference_line = None
    zoom_opt = None
    main_subplot_xlim = None

    last_time_point = 0
    current_time_point_before_callback = 0
    dict_of_saved_times = None

    # If False, will load faster but can't use tracklet correcting features
    load_tracklets = True

    # For optional napari layers
    use_track_of_point: bool = False
    _track_path_visible = False
    manualNeuronNameEditor: NeuronNameEditor = None
    manualNeuropalNeuronNameEditor: NeuronNameEditor = None
    shortcutsWindow: QtWidgets.QDialog = None
    suggestedIdSlider: QtWidgets.QSlider = None  # Only if there are suggested IDs
    _last_suggested_neuron: str = None
    plot_dock: QtWidgets.QDockWidget = None  # Around the plot, below the 3D view

    # All shortcuts, which are also shown in the GUI (button "Show all shortcuts"), except for _unavailable_shortcuts
    # Title -> (key, description, name of the method, keyword arguments of the method)
    keyboard_shortcuts = {
        "Time": [
            ('d', "Next time point", 'zoom_next', {}),
            ('a', "Previous time point", 'zoom_previous', {}),
            ('Shift-d', "5 time points forward", 'zoom_next', dict(dt=5)),
            ('Shift-a', "5 time points back", 'zoom_previous', dict(dt=5)),
            ('Shift-z', "Return to where you were before the last change of time", 'zoom_last_time_point', {}),
            ('f', "Jump to just before the next gap in the plot", 'zoom_to_next_nan', {}),
            *[(f'Ctrl-{i}', "Remember this time point as number 1 to 4", 'save_time_as_shortcut', dict(i=i))
              for i in range(1, 5)],
            *[(f'{i}', "Jump to the remembered time point", 'jump_time_using_shortcut', dict(i=i))
              for i in range(1, 5)],
        ],
        "Suggested IDs": [
            ('n', "Go to the next neuron that has a suggested ID, but no manual ID. Starts with the most confident one, "
                  "and leaves out the names that are hidden by the slider Suggested IDs", 'go_to_next_suggested_id', {}),
            ('Shift-n', "Go back to the previous one", 'go_to_next_suggested_id', dict(step=-1)),
            ('y', "Accept the suggested ID of the neuron in the plot (never replaces another ID)",
             'accept_suggested_id_of_current_neuron', {}),
        ],
        "Show or hide layers": [
            ('Shift-s', "Colored segmentation (also selects it, so that you can click on neurons)",
             'toggle_colored_segmentation_layer', {}),
            ('s', "Raw segmentation (also selects it)", 'toggle_raw_segmentation_layer', {}),
            ('Shift-q', "Neuropal segmentation (also selects it)", 'toggle_neuropal_segmentation_layer', {}),
            ('Shift-e', "Manual IDs", 'toggle_manual_ids', {}),
            ('Shift-w', "Neuron IDs (the numbers)", 'toggle_neuron_ids', {}),
        ],
        "Tracklets": [
            ('j', "Jump to the end of the current tracklet", 'zoom_to_end_of_current_tracklet', {}),
            ('h', "Jump to the start of the current tracklet", 'zoom_to_start_of_current_tracklet', {}),
            ('g', "Jump to the next conflict of the current tracklet", 'zoom_to_next_conflict', {}),
            ('q', "Split the current tracklet and keep the past (only if the plot shows tracklets)", 'split_current_tracklet_keep_left', {}),
            ('e', "Split the current tracklet and keep the future (only if the plot shows tracklets)", 'split_current_tracklet_keep_right', {}),
            ('c', "Save the current tracklet to the neuron, if there is no conflict (only if the plot shows tracklets)",
             'save_current_tracklet_to_neuron', {}),
            ('w', "Clear the current tracklet", 'clear_current_tracklet', {}),
            ('Shift-c', "Select the tracklet that the neuron has at this time point",
             'change_tracklet_to_currently_attached_tracklet', {}),
            ('x', "Save the selected segmentation to the current tracklet", 'save_segmentation_to_tracklet', {}),
            ('r', "Clear the selected segmentations", 'clear_current_segmentations', {}),
            ('v', "Print the tracklets of the neuron in the terminal", 'print_tracklets', {}),
            ('Shift-t', "Remove the layers of all tracklets", 'remove_all_tracklet_napari_layers', {}),
            ('Shift-f', "Jump to the next difference to the ground truth", 'zoom_to_next_ground_truth_conflict', {}),
            ('Shift-Alt-Ctrl-t', "Careful: remove all tracklets of the neuron after this time point",
             'remove_all_tracklets_after_current_time', {}),
        ],
        "Rarely needed": [
            ('Shift-r', "Draw the plot again", 'update_trace_or_tracklet_subplot', {}),
            ('Shift-p', "Add the default layers that are missing", 'refresh_default_napari_layers', {}),
            ('Shift-u', "Careful: calculate the segmentation metadata of this time point again",
             'refresh_segmentation_metadata', {}),
        ],
    }
    # Title -> (click, description); see add_neuron_selection_callback and connect_tracklet_clicking_callback
    mouse_shortcuts = {
        "Click on a neuron in the layer Colored segmentation (select the layer first)": [
            ("Click", "Show the trace of the neuron"),
            ("Right-click", "Use the neuron as the reference trace"),
            ("Middle-click", "Go to the neuron in the table of neuron names, to type an ID"),
            ("Ctrl + click", "Accept the suggested ID (never replaces another ID)"),
            ("Ctrl + middle-click", "Mark the neuron as invalid, in the column Notes"),
        ],
        "Click on a neuron in the layer Neuropal segmentation": [
            ("Middle-click", "Go to the neuron in the (blue) Neuropal table of neuron names"),
            ("Ctrl + middle-click", "Mark the neuron as invalid, in the column Notes"),
        ],
        "Click on a neuron in the layer Raw segmentation (turn on interactivity first)": [
            ("Click", "Select the tracklet"),
            ("Ctrl + click", "Select the segmentation"),
        ],
        "Click on the plot": [
            ("Click", "Jump to this time point"),
        ],
    }

    logger: logging.Logger = None
    custom_timeseries: pd.DataFrame = None

    _disable_callbacks = False

    def __init__(self, project_data: ProjectData, app: QApplication, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
        if not project_data.project_config.has_valid_self_path:
            self.load_tracklets = False  # Standalone NWB files have no editable tracklets.
        if self.load_tracklets:
            project_data.check_data_desyncing(raise_error=True)

        super(QtWidgets.QWidget, self).__init__()
        self.verticalLayoutWidget = QtWidgets.QWidget(self)
        self.verticalLayout = QtWidgets.QVBoxLayout(self.verticalLayoutWidget)
        self.dat = project_data
        self.main_window = app

        # On small screens, not all buttons fit
        self.panel = ScrollablePanel(self.verticalLayoutWidget)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.panel)

        # Helper fields for subplots
        self.tracklet_lines = {}
        self.time_line = None
        self.outlier_line = None
        self.main_subplot_xlim = []
        self.current_subplot_xlim = None
        self.zoom_opt = {'zoom': None, 'ind_within_layer': 0, 'layer_is_full_size_and_single_neuron': False,
                         'layer_name': 'final_track'}
        try:
            self.logger = project_data.project_config.setup_logger('trace_explorer.log')
        except AttributeError:
            self.logger = project_data.logger
        if self.load_tracklets:
            project_data.tracklet_annotator.logger = self.logger
        self.logger.debug("Finished initializing Trace Explorer object")

        modes, self.initial_channel, self.traces_mode_calculation_options = _trace_explorer_modes(self.dat)
        self.neurons_by_channel = modes
        self.trace_channels = list(self.neurons_by_channel)
        self.tracklet_mode_calculation_options = ['z', 'volume', 'likelihood', 'brightness_red']

        self.dict_of_saved_times = dict()
        self.confidence_of_suggested_ids = {}  # In percent
        self.list_of_gt_correction_widgets = []

        # Traces that were already calculated: {options: {neuron name: trace}}
        self._calculated_traces = defaultdict(dict)
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.timeout.connect(self._calculate_other_traces)

        # Load custom timeseries if available
        self._load_custom_timeseries()

    def _load_custom_timeseries(self):
        """Load custom timeseries CSVs from behavior/custom_timeseries/ if available."""
        try:
            if not hasattr(self.dat, 'project_config'):
                self.custom_timeseries = pd.DataFrame()
                return

            project_dir = Path(self.dat.project_config.project_dir)
            csv_data = load_custom_timeseries_csvs(get_custom_timeseries_path(project_dir))

            if csv_data:
                # Determine target length from neural data
                if hasattr(self.dat, 'x_for_plots') and self.dat.x_for_plots is not None:
                    target_length = len(self.dat.x_for_plots)
                elif hasattr(self.dat, 'red_traces') and self.dat.red_traces is not None:
                    target_length = len(self.dat.red_traces)
                else:
                    target_length = len(next(iter(csv_data.values())))

                self.custom_timeseries = resample_timeseries_to_target_length(csv_data, target_length)
                self.logger.info("Loaded %d custom timeseries", len(self.custom_timeseries.columns))
            else:
                self.custom_timeseries = pd.DataFrame()
        except Exception as e:
            self.logger.warning("Could not load custom timeseries: %s", e)
            self.custom_timeseries = pd.DataFrame()

    def setup_ui(self, viewer: napari.Viewer):

        self.logger.debug("Starting main UI setup")
        # Load dataframe and path to outputs
        self.viewer = viewer

        if not self.neurons_by_channel:
            msg = ("No traces found: the neuron list is empty, so the trace explorer cannot display anything. "
                   "This usually means segmentation or tracking failed, or the wrong project was loaded. "
                   "Check that earlier pipeline steps completed and that segmentation parameters "
                   "match this dataset.")
            self.logger.error(msg)
            show_project_sanity_problems([msg], parent=self, fatal=True)
            raise NoNeuronsError("cannot open trace explorer: no neurons/traces found")

        # BOX 1: Change neurons (dropdown)
        self.groupBox1NeuronSelection = QtWidgets.QGroupBox("Selection", self.verticalLayoutWidget)
        self.vbox1 = QtWidgets.QVBoxLayout(self.groupBox1NeuronSelection)
        self.changeNeuronDropdown = QtWidgets.QComboBox()
        self.changeNeuronDropdown.currentIndexChanged.connect(self._select_neuron_using_dropdown)
        self.vbox1.addWidget(self.changeNeuronDropdown)

        # Change traces vs tracklet mode (we need the class even if we don't have the button)
        self.changeTraceTrackletDropdown = QtWidgets.QComboBox()
        self.changeTraceTrackletDropdown.addItems(['traces', 'tracklets'])
        self.changeTraceTrackletDropdown.currentIndexChanged.connect(self.change_trace_tracklet_mode)
        if self.load_tracklets:
            # Do not even add the dropdown if disallowed
            self.vbox1.addWidget(self.changeTraceTrackletDropdown)

        if self.load_tracklets:
            self.changeInteractivityCheckbox = QtWidgets.QCheckBox("Turn on interactivity? "
                                                                   "NOTE: only Raw_segmentation layer is interactive")
            self.changeInteractivityCheckbox.stateChanged.connect(self.update_interactivity)
            self.vbox1.addWidget(self.changeInteractivityCheckbox)
        else:
            self.changeInteractivityCheckbox = QtWidgets.QCheckBox("Tracklet interactivity is NOT enabled")
            self.changeInteractivityCheckbox.setEnabled(False)

        # More complex groupBoxes:
        self._setup_trace_filtering_buttons()
        self._setup_layer_creation_buttons()
        self._setup_suggested_id_slider()
        if self.load_tracklets:
            self._setup_tracklet_correction_buttons()
            # self._setup_gt_correction_shortcut_buttons()
            self._setup_segmentation_correction_buttons()

        # Move full saving button out into it's own section
        self.groupBox7SaveData = QtWidgets.QGroupBox("Saving Data", self.verticalLayoutWidget)
        self.formlayout7 = QtWidgets.QFormLayout(self.groupBox7SaveData)
        self.mainSaveButton = QtWidgets.QPushButton("Save all to disk")
        self.mainSaveButton.pressed.connect(self.save_everything_to_disk)
        msg = "IDs"
        if self.load_tracklets:
            msg = f"Masks, Tracklets, and {msg}"
        self.formlayout7.addRow(msg, self.mainSaveButton)

        self.showShortcutsButton = QtWidgets.QPushButton("Show all shortcuts")
        self.showShortcutsButton.pressed.connect(self.show_all_shortcuts)
        self.verticalLayout.addWidget(self.showShortcutsButton)

        self.verticalLayout.addWidget(self.groupBox1NeuronSelection)
        self.verticalLayout.addWidget(self.groupBox2TraceCalculation)
        if self.load_tracklets:
            self.verticalLayout.addWidget(self.groupBox3TrackletCorrection)
            # self.verticalLayout.addWidget(self.groupBox5)
            self.verticalLayout.addWidget(self.groupBox6SegmentationCorrection)
        self.verticalLayout.addWidget(self.groupBox5LayerCreation)
        self.verticalLayout.addWidget(self.groupBox7SaveData)
        if self.suggestedIdSlider is not None:
            self.verticalLayout.addWidget(self.groupBox8SuggestedIds)
        self.verticalLayout.addStretch(1)  # Otherwise the boxes are spread out on large screens
        self.panel.set_up_wheel_and_keys()

        try:
            self.initialize_track_layers()
        except Exception as e:
            self.logger.warning("Could not initialize spatial overlays: %s", e)
        self.initialize_shortcuts()
        self.connect_napari_callbacks()
        self.initialize_trace_or_tracklet_subplot()
        if self.load_tracklets:
            self.update_interactivity()

        self.viewer.window._qt_window.closeEvent = partial(
            on_close,
            self.viewer.window._qt_window,
            widget=self,
            callbacks=[self.save_everything_to_disk]
        )

        # Set detailed titles
        self.viewer.title = f"Trace Explorer for project: {self.dat.project_dir}"

        # Open a new window with manual neuron name editing, if you have permissions in the project
        self.manualNeuronNameEditor = self.dat.build_neuron_editor_gui()
        if self.manualNeuronNameEditor is not None:
            update_func = lambda *args: self.update_neuron_id_strings_in_layer(*args, neuropal=False)
            self.manualNeuronNameEditor.annotation_updated.connect(update_func)
            self.manualNeuronNameEditor.multiple_annotations_updated.connect(update_func)
            # The table is not updated yet when it sends the signal
            update_title = lambda *args: QTimer.singleShot(0, self.update_subplot_title)
            self.manualNeuronNameEditor.annotation_updated.connect(update_title)
            self.manualNeuronNameEditor.multiple_annotations_updated.connect(update_title)
            self.manualNeuronNameEditor.setWindowTitle(f"Fluorescence Neuron Name Editor for project: {self.dat.project_dir}")
            self.manualNeuronNameEditor.show()
            self.manualNeuronNameEditor.offer_to_restore_unsaved_changes()
        self.add_neuron_selection_callback()

        # Optional: add neuropal layer interactivity
        if self.dat.neuropal_manager.segmentation_succeeded:
            self.manualNeuropalNeuronNameEditor = self.dat.build_neuron_editor_gui(neuropal_subproject=True)
            if self.manualNeuropalNeuronNameEditor is not None:
                update_func = lambda *args: self.update_neuron_id_strings_in_layer(*args, neuropal=True)
                self.manualNeuropalNeuronNameEditor.annotation_updated.connect(update_func)
                self.manualNeuropalNeuronNameEditor.multiple_annotations_updated.connect(update_func)
                self.manualNeuropalNeuronNameEditor.setWindowTitle(f"Neuropal Neuron Name Editor for project: {self.dat.project_dir}")
                # Change the background to light blue to differentiate from the other window
                self.manualNeuropalNeuronNameEditor.setStyleSheet("background-color: lightblue;")
                self.manualNeuropalNeuronNameEditor.show()
                self.manualNeuropalNeuronNameEditor.offer_to_restore_unsaved_changes()

            self.add_neuron_selection_callback(neuropal=True)
        else:
            self.manualNeuropalNeuronNameEditor = None

        # To click on the neurons, their layer must be selected and visible. For tracklets, it's another layer
        if self.colored_seg_layer is not None and not self.load_tracklets:
            self.viewer.layers.selection.active = self.colored_seg_layer
            self.colored_seg_layer.visible = True

        # The plot was made before the table, so its title does not have the manual or suggested ID yet
        self.update_subplot_title()

        self.logger.debug("Finished main UI setup")

    def _setup_trace_filtering_buttons(self):
        # Change traces (dropdown)
        self.groupBox2TraceCalculation = QtWidgets.QGroupBox("Trace calculation options", self.verticalLayoutWidget)
        self.formlayout3 = QtWidgets.QFormLayout(self.groupBox2TraceCalculation)

        # Each entry says what it shows (e.g. 'Ratio: signal / reference (Ch1 / Ch0)'); its data is the trace mode
        self.changeChannelDropdown = QtWidgets.QComboBox()
        for mode in self.trace_channels:
            self.changeChannelDropdown.addItem(self.trace_mode_label(mode), mode)
        self.changeChannelDropdown.setCurrentIndex(self.changeChannelDropdown.findData(self.initial_channel))
        stored = self.initial_channel == 'SignalDFoF'
        self.changeChannelDropdown.currentIndexChanged.connect(self._change_trace_channel)
        self.formlayout3.addRow("Trace calculation mode:", self.changeChannelDropdown)

        if self.load_tracklets:
            self.changeSubplotMarkerDropdown = QtWidgets.QComboBox()
            self.changeSubplotMarkerDropdown.addItems(['line', 'dots'])
            self.changeSubplotMarkerDropdown.currentIndexChanged.connect(self.update_trace_or_tracklet_subplot)
            self.formlayout3.addRow("Tracklet subplot marker:", self.changeSubplotMarkerDropdown)

        self.changeTraceCalculationDropdown = QtWidgets.QComboBox()
        self.changeTraceCalculationDropdown.addItems(self.traces_mode_calculation_options)
        # , 'likelihood' ... Too short in time, so crashes
        self.changeTraceCalculationDropdown.currentIndexChanged.connect(self.update_trace_or_tracklet_subplot)
        self.formlayout3.addRow("Trace calculation (y axis):", self.changeTraceCalculationDropdown)
        # Change trace filtering (dropdown)
        self.changeTraceFilteringDropdown = QtWidgets.QComboBox()
        self.changeTraceFilteringDropdown.addItems(['no_filtering', 'rolling_mean', 'linear_interpolation',
                                                    'strong_rolling_mean', 'gaussian_moving_average'])
        self.changeTraceFilteringDropdown.setCurrentText('no_filtering' if stored else 'rolling_mean')
        self.changeTraceFilteringDropdown.currentIndexChanged.connect(self.update_trace_subplot)
        self.formlayout3.addRow("Trace filtering:", self.changeTraceFilteringDropdown)
        # Change trace filtering (dropdown)
        self.changeResidualModeDropdown = QtWidgets.QComboBox()
        self.changeResidualModeDropdown.addItems(['none', 'pca', 'nmf'])
        self.changeResidualModeDropdown.setCurrentText('none')
        self.changeResidualModeDropdown.currentIndexChanged.connect(self.update_trace_subplot)
        self.formlayout3.addRow("Residual Mode:", self.changeResidualModeDropdown)
        # Change trace outlier removal (checkbox)
        self.changeTraceOutlierCheckBox = QtWidgets.QCheckBox()
        self.changeTraceOutlierCheckBox.setChecked(not stored)
        self.changeTraceOutlierCheckBox.stateChanged.connect(self.update_trace_subplot)
        self.formlayout3.addRow("Remove outliers?", self.changeTraceOutlierCheckBox)
        # Do bleach correction
        self.changeBleachCorrectionCheckBox = QtWidgets.QCheckBox()
        self.changeBleachCorrectionCheckBox.setChecked(not stored)
        self.changeBleachCorrectionCheckBox.setEnabled(not stored)
        self.changeBleachCorrectionCheckBox.stateChanged.connect(self.update_trace_subplot)
        self.formlayout3.addRow("Do bleach correction?", self.changeBleachCorrectionCheckBox)
        # Interpolate nan or not
        self.changeInterpolationModeDropdown = QtWidgets.QCheckBox()
        self.changeInterpolationModeDropdown.setChecked(False)
        self.changeInterpolationModeDropdown.stateChanged.connect(self.update_trace_subplot)
        self.formlayout3.addRow("Interpolate nan?", self.changeInterpolationModeDropdown)
        # Changing display in Neuron ID layer
        # self.changeNeuronIdLayer = QtWidgets.QCheckBox()
        # self.changeNeuronIdLayer.setChecked(False)
        # self.changeNeuronIdLayer.stateChanged.connect(self.switch_neuron_id_strings)
        # self.formlayout3.addRow("Display manual IDs?", self.changeNeuronIdLayer)
        # Display ppca outlier candidates (checkbox)
        self.ppcaOutlierOverlayCheckbox = QtWidgets.QCheckBox()
        self.ppcaOutlierOverlayCheckbox.setChecked(False)
        self.ppcaOutlierOverlayCheckbox.stateChanged.connect(self.add_or_remove_tracking_outliers)
        self.formlayout3.addRow("Show PPCA outliers?", self.ppcaOutlierOverlayCheckbox)
        # REMOVE ppca outlier candidates (checkbox)
        self.ppcaOutlierRemovalCheckbox = QtWidgets.QCheckBox()
        self.ppcaOutlierRemovalCheckbox.setChecked(False)
        self.ppcaOutlierRemovalCheckbox.stateChanged.connect(self.update_trace_subplot)
        self.formlayout3.addRow("Remove PPCA outliers?", self.ppcaOutlierRemovalCheckbox)
        # Change behavior shading (dropdown)
        # Note: QListWidget allows multiple selection, but the display is very large... so use QComboBox instead
        # Note also that most updates don't change the shading, so this has to fully rebuild the plot
        self.changeSubplotShading = QtWidgets.QComboBox()
        # self.changeSubplotShading.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        try:
            unique_behaviors = self.dat.worm_posture_class.all_found_behaviors(convert_to_strings=True,
                                                                               fluorescence_fps=True)
        except (NoBehaviorAnnotationsError, AttributeError):
            unique_behaviors = []
        unique_behaviors.insert(0, 'none')
        self.changeSubplotShading.addItems(unique_behaviors)
        self.changeSubplotShading.currentIndexChanged.connect(self.update_behavior_shading)
        self.formlayout3.addRow("Shaded behaviors:", self.changeSubplotShading)
        # self.changeTrackingOutlierCheckBox = QtWidgets.QCheckBox()
        # self.changeTrackingOutlierCheckBox.stateChanged.connect(self.update_trace_subplot)
        # self.formlayout3.addRow("Remove outliers (tracking confidence)?", self.changeTrackingOutlierCheckBox)

        # Add reference neuron trace (also allows behaviors and custom timeseries)
        self.changeReferenceTrace = QtWidgets.QComboBox()
        self._set_neuron_choices(self.neurons_by_channel[self.initial_channel])
        self.current_neuron_name = self.changeNeuronDropdown.currentText()
        self.changeReferenceTrace.currentIndexChanged.connect(self.update_reference_trace)
        self.formlayout3.addRow("Reference trace:", self.changeReferenceTrace)

    def _set_neuron_choices(self, names):
        references = ['None', *names, *WormFullVideoPosture.beh_aliases_stable()]
        if self.custom_timeseries is not None:
            references.extend(f"custom:{n}" for n in self.custom_timeseries.columns)
        for dropdown, choices in ((self.changeNeuronDropdown, names), (self.changeReferenceTrace, references)):
            previous = dropdown.currentText()
            # A redraw while repopulating would request an empty or out-of-channel neuron.
            with QSignalBlocker(dropdown):
                dropdown.clear()
                dropdown.addItems(choices)
                dropdown.setCurrentText(previous)

    def _set_trace_choices(self):
        channel = self.current_trace_channel
        names = self.neurons_by_channel[channel]
        self._set_neuron_choices(names)
        self.traces_mode_calculation_options = _trace_measurements(self.dat, channel, names)
        dropdown = self.changeTraceCalculationDropdown
        previous = dropdown.currentText()
        with QSignalBlocker(dropdown):
            dropdown.clear()
            dropdown.addItems(self.traces_mode_calculation_options)
            dropdown.setCurrentText(previous)

    @property
    def current_trace_channel(self) -> str:
        """The trace mode selected in the dropdown, e.g. 'ratio'"""
        return self.changeChannelDropdown.currentData()

    def trace_mode_label(self, mode) -> str:
        red, green = raw_channel_names(self.dat)
        return trace_mode_label(mode, red, green, single_channel=self.dat.is_single_channel)

    def _change_trace_channel(self):
        if self.changeTraceTrackletDropdown.currentText() == 'traces':
            self._set_trace_choices()
            if (self.current_neuron_name != self.changeNeuronDropdown.currentText()
                    or (self.dat.red_traces is not None and self.dat.green_traces is not None
                        and not trace_tables_share_neuron_ids(self.dat.red_traces, self.dat.green_traces))):
                self._sync_selected_neuron()
            self.update_trace_subplot()

    def _setup_layer_creation_buttons(self):
        self.groupBox5LayerCreation = QtWidgets.QGroupBox("New layer creation", self.verticalLayoutWidget)
        self.formlayout8 = QtWidgets.QFormLayout(self.groupBox5LayerCreation)

        self.addReferenceHeatmap = QtWidgets.QPushButton("Add Layer")
        self.addReferenceHeatmap.pressed.connect(self.add_layer_colored_by_correlation_to_current_neuron)
        self.formlayout8.addRow("Correlation to current trace:", self.addReferenceHeatmap)

        self.addReferenceTraceHeatmap = QtWidgets.QPushButton("Add Layer")
        self.addReferenceTraceHeatmap.pressed.connect(self.add_layer_colored_by_correlation_to_reference_trace)
        self.formlayout8.addRow("Correlation to reference trace:", self.addReferenceTraceHeatmap)


    def _setup_suggested_id_slider(self):
        """Slider to only show the more confident names in the layer 'Suggested IDs', if there is one"""
        if self.suggested_id_layer is None:
            return
        suggestions = self.dat.df_suggested_ids
        suggestions = suggestions[suggestions['ID1'] != '']
        if len(suggestions) == 0:
            return
        # In percent. The user may have edited the file: names without a confidence count as the least confident
        confidence = (pd.to_numeric(suggestions['Confidence'], errors='coerce') * 100).round().clip(0, 100)
        lowest = 0 if confidence.isna().all() else int(confidence.min())
        self.confidence_of_suggested_ids = dict(zip(suggestions['Neuron ID'], confidence.fillna(lowest)))

        self.groupBox8SuggestedIds = QtWidgets.QGroupBox("Suggested IDs", self.verticalLayoutWidget)
        layout = QtWidgets.QVBoxLayout(self.groupBox8SuggestedIds)
        self.suggestedIdSlider = QtWidgets.QSlider(Qt.Horizontal)
        self.suggestedIdSlider.setRange(lowest, 100)
        self.suggestedIdSlider.setPageStep(5)
        # Otherwise the arrow keys would move the slider after a click on it, and not the time
        self.suggestedIdSlider.setFocusPolicy(Qt.NoFocus)
        self.suggestedIdSlider.setToolTip("Hides the less confident names in the layer Suggested IDs. "
                                          "Does not change the table of neuron names")
        self.suggestedIdSliderLabel = QtWidgets.QLabel()
        layout.addWidget(self.suggestedIdSliderLabel)
        layout.addWidget(self.suggestedIdSlider)
        self._update_suggested_id_slider_label()
        self.suggestedIdSlider.valueChanged.connect(self.filter_suggested_ids)
        # The user can remove the layer and add it again
        self.viewer.layers.events.inserted.connect(
            lambda event: self._hide_uncertain_suggested_ids() if event.value.name == 'Suggested IDs' else None)

    def _update_suggested_id_slider_label(self):
        threshold = self.suggestedIdSlider.value()
        num_shown = sum(c >= threshold for c in self.confidence_of_suggested_ids.values())
        self.suggestedIdSliderLabel.setText(f"Show names that are at least {threshold}% confident "
                                            f"({num_shown} of {len(self.confidence_of_suggested_ids)})")

    def filter_suggested_ids(self):
        """Only show the suggested IDs that are at least as confident as the slider says. Also shows the layer"""
        self._update_suggested_id_slider_label()
        self._hide_uncertain_suggested_ids()
        layer = self.suggested_id_layer
        if layer is not None and not layer.visible:  # Would also be drawn again if it is visible already
            layer.visible = True

    def _hide_uncertain_suggested_ids(self):
        layer = self.suggested_id_layer
        if layer is None:
            return
        confidence = _values_of_labels(layer, self.confidence_of_suggested_ids)
        shown = (confidence >= self.suggestedIdSlider.value()).to_numpy()
        if not np.array_equal(shown, layer.shown):
            layer.shown = shown

    def go_to_next_suggested_id(self, step=1):
        """
        Selects the next neuron that has a suggested ID (as confident as the slider says), but no manual ID

        Parameters
        ----------
        step: 1, or -1 for the previous neuron
        """
        if self.manualNeuronNameEditor is None or self.suggestedIdSlider is None:
            show_warning("There are no suggested IDs in this project.")
            return
        manual_ids = self.manualNeuronNameEditor.original2custom()
        confidence, threshold = self.confidence_of_suggested_ids, self.suggestedIdSlider.value()
        neurons = sorted(confidence, key=confidence.get, reverse=True)
        to_do = [n for n in neurons if confidence[n] >= threshold and self.changeNeuronDropdown.findText(n) >= 0
                 and manual_ids.get(n) in ('', n)]  # Neurons without an ID may have their own name
        if len(to_do) == 0:
            message = "There are no more neurons with a suggested ID, but without a manual ID."
            if threshold > min(confidence.values()):
                message += " To see less confident names, move the slider Suggested IDs."
            show_info(message)
            return
        # Continue from the last neuron, also if it has an ID now. In a circle
        if self._last_suggested_neuron in neurons:
            i = neurons.index(self._last_suggested_neuron)
            neurons = neurons[i + 1:] + neurons[:i + 1] if step > 0 else neurons[i:] + neurons[:i]
        neuron = [n for n in neurons if n in to_do][0 if step > 0 else -1]
        if self._last_suggested_neuron is None and self.final_track_layer is not None:
            self.final_track_layer.visible = True  # Only once: the user may want to hide it
        self._last_suggested_neuron = neuron
        if neuron == self.changeNeuronDropdown.currentText():
            self.zoom_using_current_neuron_or_tracklet()  # Selecting it again would do nothing
        self.select_neuron(neuron)
        self._go_to_time_with_current_neuron()

    def _go_to_time_with_current_neuron(self):
        """If the selected neuron is not tracked at this time point, go to the closest one where it is"""
        if self.final_track_layer is None:
            return
        tzxy = np.asarray(self.final_track_layer.data)
        times = tzxy[np.isfinite(tzxy).all(axis=1) & (tzxy[:, 2:] > 0).all(axis=1), 0]
        if len(times) > 0 and self.t not in times:
            change_viewer_time_point(self.viewer, t_target=int(times[np.abs(times - self.t).argmin()]))

    def accept_suggested_id_of_current_neuron(self):
        if self.manualNeuronNameEditor is None:
            show_warning("The table of neuron names is not open, so IDs can't be changed.")
            return
        accepted, message = self.manualNeuronNameEditor.accept_suggested_id(self.changeNeuronDropdown.currentText())
        (show_info if accepted else show_warning)(message)

    def _setup_general_shortcut_buttons(self):
        self.groupBox3b = QtWidgets.QGroupBox("General shortcuts", self.verticalLayoutWidget)
        self.vbox3b = QtWidgets.QVBoxLayout(self.groupBox3b)

        # self.refreshButton = QtWidgets.QPushButton("Refresh Subplot (r)")
        # self.refreshButton.pressed.connect(self.update_trace_or_tracklet_subplot)
        # self.vbox3b.addWidget(self.refreshButton)

        self.refreshDefaultLayersButton = QtWidgets.QPushButton("Refresh Default Napari Layers")
        self.refreshDefaultLayersButton.pressed.connect(self.refresh_default_napari_layers)
        self.vbox3b.addWidget(self.refreshDefaultLayersButton)

        self.printTrackletsButton = QtWidgets.QPushButton("Print tracklets attached to current neuron (v)")
        self.printTrackletsButton.pressed.connect(self.print_tracklets)
        self.vbox3b.addWidget(self.printTrackletsButton)

        # self.zoom1Button = QtWidgets.QPushButton("Next time point (d)")
        # self.zoom1Button.pressed.connect(self.zoom_next)
        # self.vbox3b.addWidget(self.zoom1Button)
        # self.zoom2Button = QtWidgets.QPushButton("Previous time point (a)")
        # self.zoom2Button.pressed.connect(self.zoom_previous)
        # self.vbox3b.addWidget(self.zoom2Button)
        self.zoom3Button = QtWidgets.QPushButton("Zoom to next time with nan (f)")
        self.zoom3Button.pressed.connect(self.zoom_to_next_nan)
        self.vbox3b.addWidget(self.zoom3Button)

    def _setup_tracklet_correction_buttons(self):
        # BOX 4: tracklet shortcuts
        self.groupBox3TrackletCorrection = QtWidgets.QGroupBox("Tracklet Correction", self.verticalLayoutWidget)
        self.vbox4 = QtWidgets.QVBoxLayout(self.groupBox3TrackletCorrection)

        # self.trackletHint1 = QtWidgets.QLabel("Normal Click: Select tracklet attached to neuron")
        # self.vbox4.addWidget(self.trackletHint1)

        self.recentTrackletSelector = QtWidgets.QComboBox()
        self.vbox4.addWidget(self.recentTrackletSelector)
        self.recentTrackletSelector.currentIndexChanged.connect(self.change_tracklets_using_dropdown)
        self.recentTrackletSelector.setToolTip("Select from history of recent tracklets")

        # self.zoom4Button = QtWidgets.QPushButton("Zoom to next time with tracklet conflict (g)")
        # self.zoom4Button.pressed.connect(self.zoom_to_next_conflict)
        # self.zoom4Button.setToolTip("Note: does nothing if there is no tracklet selected")
        # self.vbox4.addWidget(self.zoom4Button)
        self.zoom5Button = QtWidgets.QPushButton("Jump to end of current tracklet (j)")
        self.zoom5Button.pressed.connect(self.zoom_to_end_of_current_tracklet)
        self.vbox4.addWidget(self.zoom5Button)
        self.zoom6Button = QtWidgets.QPushButton("Jump to beginning of current tracklet (h)")
        self.zoom6Button.pressed.connect(self.zoom_to_start_of_current_tracklet)
        self.vbox4.addWidget(self.zoom6Button)

        # Splitting and removing shortcuts
        self.toggleSegButton = QtWidgets.QPushButton("Toggle Raw segmentation layer (s)")
        self.toggleSegButton.pressed.connect(self.toggle_raw_segmentation_layer)
        self.splitTrackletButton1 = QtWidgets.QPushButton("Split current tracklet (keep past) (q)")
        self.splitTrackletButton1.pressed.connect(self.split_current_tracklet_keep_left)
        self.vbox4.addWidget(self.splitTrackletButton1)
        self.splitTrackletButton2 = QtWidgets.QPushButton("Split current tracklet (keep future) (e)")
        self.splitTrackletButton2.pressed.connect(self.split_current_tracklet_keep_right)
        self.vbox4.addWidget(self.splitTrackletButton2)
        self.clearTrackletButton = QtWidgets.QPushButton("Clear current tracklet (w)")
        self.clearTrackletButton.pressed.connect(self.clear_current_tracklet)
        self.vbox4.addWidget(self.clearTrackletButton)
        self.removeTrackletButton1 = QtWidgets.QPushButton("Remove OTHER tracklets with time conflicts")
        self.removeTrackletButton1.pressed.connect(self.remove_time_conflicts)
        self.vbox4.addWidget(self.removeTrackletButton1)
        self.removeTrackletButton2 = QtWidgets.QPushButton("Remove current tracklet from all neurons")
        self.removeTrackletButton2.pressed.connect(self.remove_tracklet_from_all_matches)
        self.vbox4.addWidget(self.removeTrackletButton2)
        self.appendTrackletButton = QtWidgets.QPushButton("Save current tracklet to neuron (IF conflict-free) (c)")
        self.appendTrackletButton.pressed.connect(self.save_current_tracklet_to_neuron)
        self.appendTrackletButton.setToolTip("Note: check console for more details of the conflict")
        self.vbox4.addWidget(self.appendTrackletButton)

        self.saveSegmentationToTrackletButton = QtWidgets.QPushButton("Save current segmentation "
                                                                      "to current tracklet (x)")
        self.saveSegmentationToTrackletButton.pressed.connect(self.save_segmentation_to_tracklet)
        self.vbox4.addWidget(self.saveSegmentationToTrackletButton)

        self.deleteSegmentationFromTrackletButton = QtWidgets.QPushButton("Delete current segmentation "
                                                                          "from current tracklet")
        self.deleteSegmentationFromTrackletButton.pressed.connect(self.delete_segmentation_from_tracklet)
        self.vbox4.addWidget(self.deleteSegmentationFromTrackletButton)

        self.saveTrackletsStatusLabel = QtWidgets.QLabel("STATUS: No tracklet loaded")
        self.vbox4.addWidget(self.saveTrackletsStatusLabel)

        self.list_of_tracklet_correction_widgets = [
            self.recentTrackletSelector,
            self.zoom5Button,
            self.zoom6Button,
            self.toggleSegButton,
            self.splitTrackletButton1,
            self.splitTrackletButton2,
            self.clearTrackletButton,
            self.removeTrackletButton1,
            self.removeTrackletButton2,
            self.appendTrackletButton,
            self.saveSegmentationToTrackletButton,
            self.deleteSegmentationFromTrackletButton
        ]

    def _setup_gt_correction_shortcut_buttons(self):
        self.groupBox5 = QtWidgets.QGroupBox("Ground Truth Correction (requires annotated ground truth)", self.verticalLayoutWidget)
        self.vbox5 = QtWidgets.QVBoxLayout(self.groupBox5)

        # Ground truth conflict buttons
        # self.gtDropdown = QtWidgets.QComboBox()
        # neurons_with_conflict = list(self.dat.tracklet_annotator.gt_mismatches.keys())
        # neurons_with_conflict.sort()
        # self.gtDropdown.addItems(neurons_with_conflict)
        # self.gtDropdown.setToolTip("Note: does not work if there are no ground truth neurons")
        # self.vbox5.addWidget(self.gtDropdown)

        self.zoom6Button = QtWidgets.QPushButton("Jump to next model vs. ground truth conflict")
        self.zoom6Button.setToolTip("shift-f")
        self.zoom6Button.pressed.connect(self.zoom_to_next_ground_truth_conflict)
        self.vbox5.addWidget(self.zoom6Button)
        self.resolveConflictButton = QtWidgets.QPushButton("Resolve current model vs. ground truth conflict")
        self.resolveConflictButton.setToolTip("shift-w")
        self.resolveConflictButton.pressed.connect(self.resolve_current_ground_truth_conflict)
        self.vbox5.addWidget(self.resolveConflictButton)

        self.list_of_gt_correction_widgets = [
            self.zoom6Button,
            self.resolveConflictButton
        ]

        self.update_gt_correction_interactivity()

    def _setup_segmentation_correction_buttons(self):
        self.groupBox6SegmentationCorrection = QtWidgets.QGroupBox("Segmentation Correction", self.verticalLayoutWidget)
        self.formlayout6 = QtWidgets.QFormLayout(self.groupBox6SegmentationCorrection)

        self.clearSelectedSegmentationsButton = QtWidgets.QPushButton("Clear (r)")
        self.clearSelectedSegmentationsButton.pressed.connect(self.clear_current_segmentations)
        self.formlayout6.addRow("Remove selected segmentations: ", self.clearSelectedSegmentationsButton)

        self.saveSegmentationStatusLabel = QtWidgets.QLabel("No segmentation loaded")
        self.formlayout6.addRow("STATUS: ", self.saveSegmentationStatusLabel)

        # self.update_segmentation_options()

        self.list_of_segmentation_correction_widgets = [
            # self.splitSegmentationManualSliceButton,
            # self.splitSegmentationKeepOriginalIndexButton,
            self.clearSelectedSegmentationsButton,
            # self.splitSegmentationManualButton,
            # self.splitSegmentationAutomaticButton,
            # self.mainSaveButton,
        ]

    @property
    def raw_seg_layer(self):
        try:
            return self.viewer.layers['Raw segmentation']
        except KeyError:
            return None

    @property
    def colored_seg_layer(self):
        try:
            return self.viewer.layers['Colored segmentation']
        except KeyError:
            return None

    @property
    def neuropal_seg_layer(self):
        try:
            return self.viewer.layers['Neuropal segmentation']
        except KeyError:
            return None

    @property
    def neuron_id_layer(self):
        return self.viewer.layers['Neuron IDs']

    def get_manual_id_layer(self, neuropal=False):
        if not neuropal:
            return self.viewer.layers['Manual IDs']
        else:
            return self.viewer.layers['Neuropal IDs']

    @property
    def suggested_id_layer(self):
        return self.viewer.layers['Suggested IDs'] if 'Suggested IDs' in self.viewer.layers else None

    @property
    def red_data_layer(self):
        return self.viewer.layers[image_layer_names(self.dat)['Red data']]

    @property
    def final_track_layer(self):
        if 'final_track' in self.viewer.layers:
            return self.viewer.layers['final_track']
        else:
            return None

    @property
    def track_of_point_layer(self):
        return self.viewer.layers['track_of_point']

    def refresh_default_napari_layers(self):
        self.logger.warning("Undocumented shortcut!")
        self.dat.add_layers_to_viewer(self.viewer, which_layers='all', check_if_layers_exist=True,
                                      dask_for_segmentation=False)

    def refresh_segmentation_metadata(self):
        self.logger.warning("Undocumented shortcut!")
        t = self.t
        self.logger.info(f"Updating segmentation metadata at t={t}")
        red_volume = self.red_data_layer.data[t, ...]
        new_mask = self.raw_seg_layer.data[t, ...]
        self.dat.segmentation_metadata.modify_segmentation_metadata(t, new_mask, red_volume)
        self.logger.debug(f"Finished updating metadata")

    def _select_neuron_using_dropdown(self):
        self.logger.debug("USER: change neuron")
        self._sync_selected_neuron()
        if not self._disable_callbacks:
            self.update_trace_or_tracklet_subplot(preserve_xlims=False)

    def _sync_selected_neuron(self):
        self.current_neuron_name = self.changeNeuronDropdown.currentText()
        self.update_gt_correction_interactivity()
        if not self._disable_callbacks:
            # self.update_dataframe_using_final_tracks_layer()
            self.update_neuron_in_tracklet_annotator()
            try:
                self.update_track_layers()
            except Exception as e:
                # The fluorescence plot remains usable when napari rejects a spatial overlay.
                self.logger.warning("Could not update spatial overlay for %s: %s", self.current_neuron_name, e)

    def change_tracklet_to_currently_attached_tracklet(self):
        # Get tracklet that is currently attached to the selected neuron
        self.logger.debug(f"USER: change tracklet to currently attached tracklet at t={self.t}")
        if not self._disable_callbacks:
            if self.dat.tracklet_annotator is None:
                self.logger.warning("Tracklet annotator is not initialized")
                return
            target_tracklet = self.dat.tracklet_annotator.get_tracklet_attached_at_time(self.t)
            self.change_tracklets_from_gui(next_tracklet=target_tracklet)

    def change_tracklets_using_dropdown(self):
        self.change_tracklets_from_gui(self.recentTrackletSelector.currentText())

    def change_tracklets_from_gui(self, next_tracklet=None):
        self.logger.debug("USER: change tracklets from gui")
        if next_tracklet is None:
            self.logger.info("Attempted to change tracklet, but no tracklet was passed")
            return
        if not self._disable_callbacks:
            # which_tracklets_to_update = self.subplot_update_dict_for_tracklet_change(next_tracklet=next_tracklet)
            self.dat.tracklet_annotator.set_current_tracklet(next_tracklet)
            self.dat.tracklet_annotator.add_current_tracklet_to_viewer(self.viewer)
            # self.tracklet_updated_psuedo_event(which_tracklets_to_update=which_tracklets_to_update)
            self.tracklet_updated_psuedo_event()

    def change_tracklets_from_click(self):
        self.logger.debug("USER: click on segmentation")
        previous_tracklet = self.dat.tracklet_annotator.previous_tracklet_name
        next_tracklet = self.dat.tracklet_annotator.current_tracklet_name
        # which_tracklets_to_update = self.subplot_update_dict_for_tracklet_change(current_tracklet=previous_tracklet,
        #                                                                          next_tracklet=next_tracklet)
        self.tracklet_updated_psuedo_event()

    def modify_current_tracklet(self):
        self.logger.debug(f"USER: modify current tracklet: {self.current_tracklet_name}")
        # which_tracklets_to_update = self.subplot_update_dict_for_tracklet_modification()
        self.tracklet_updated_psuedo_event()

    def subplot_update_dict_for_tracklet_change(self, current_tracklet=None, next_tracklet=None):
        if current_tracklet is None:
            current_tracklet = self.current_tracklet_name
        if current_tracklet == next_tracklet:
            which_tracklets_to_update = {f"{current_tracklet}_current": 'replot'}
        else:
            which_tracklets_to_update = {f"{current_tracklet}_current": 'remove',
                                         f"{next_tracklet}_current": 'plot'}
        return which_tracklets_to_update

    def get_dict_for_tracklet_save(self, tracklet_name):
        # Remove tracklet as black, but then replot as colored
        which_tracklets_to_update = {f"{tracklet_name}_current": 'remove',
                                     tracklet_name: 'plot'}
        return which_tracklets_to_update

    def add_to_recent_tracklet_dropdown(self):
        last_tracklet = self.dat.tracklet_annotator.current_tracklet_name
        if last_tracklet is None:
            return
        current_items = [self.recentTrackletSelector.itemText(i) for i in range(self.recentTrackletSelector.count())]

        if last_tracklet in current_items:
            return

        self._disable_callbacks = True
        self.recentTrackletSelector.insertItem(0, last_tracklet)

        num_to_remember = 8
        if self.recentTrackletSelector.count() > num_to_remember:
            self.recentTrackletSelector.removeItem(num_to_remember)
        self._disable_callbacks = False

    def update_track_layers(self):
        if self.final_track_layer is None:
            return
        point_layer_data, track_layer_data = self.get_track_data()
        self.final_track_layer.data = point_layer_data
        self._update_track_of_point(track_layer_data)

        self.zoom_using_current_neuron_or_tracklet()

    def _update_track_of_point(self, data):
        if not self.use_track_of_point:
            return
        if 'track_of_point' in self.viewer.layers:
            if len(data):
                self.track_of_point_layer.data = data
            else:
                # napari Tracks cannot represent an empty path.
                self._track_path_visible = self.track_of_point_layer.visible
                self.viewer.layers.remove(self.track_of_point_layer)
        elif len(data):
            self.viewer.add_tracks(data, name='track_of_point', visible=self._track_path_visible)

    def zoom_using_current_neuron_or_tracklet(self):
        if self.zoom_opt['layer_name'] == 'final_track':
            layer = self.final_track_layer
            if layer is not None and len(layer.data) == 0:
                return
        zoom_using_layer_in_viewer(self.viewer, **self.zoom_opt)

    def update_neuron_in_tracklet_annotator(self):
        if self.dat.tracklet_annotator is None:
            return
        self.dat.tracklet_annotator.current_neuron = self.changeNeuronDropdown.currentText()

    def update_interactivity(self):
        to_be_interactive = self.changeInteractivityCheckbox.isChecked()
        if self.dat.tracklet_annotator is not None:
            self.dat.tracklet_annotator.is_currently_interactive = to_be_interactive

        if to_be_interactive:
            self.groupBox3TrackletCorrection.setTitle("Tracklet Correction (currently enabled)")
            self.groupBox6SegmentationCorrection.setTitle("Segmentation Correction (currently enabled)")
        else:
            self.groupBox3TrackletCorrection.setTitle("Tracklet Correction (currently disabled)")
            self.groupBox6SegmentationCorrection.setTitle("Segmentation Correction (currently disabled)")

        for widget in self.list_of_segmentation_correction_widgets:
            widget.setEnabled(to_be_interactive)

        for widget in self.list_of_tracklet_correction_widgets:
            widget.setEnabled(to_be_interactive)

    def update_gt_correction_interactivity(self):
        # Initialize them as interactive or not
        if self.dat.tracklet_annotator is None:
            return
        to_be_interactive = self.dat.tracklet_annotator.gt_mismatches is not None
        if to_be_interactive:
            to_be_interactive = len(self.dat.tracklet_annotator.gt_mismatches[self.current_neuron_name]) > 0
        for widget in self.list_of_gt_correction_widgets:
            widget.setEnabled(to_be_interactive)

    def save_everything_to_disk(self, is_closing=False) -> bool:
        """
        Saves the tracklet dataframe, segmentation metadata, and manual IDs (the segmentation itself is read-only)

        If something can't be saved, the user sees a warning. If is_closing, it asks whether to quit anyway

        Returns
        -------
        If everything was saved, or the user wants to quit anyway
        """
        # For some reason the progress bar doesn't show up until after the first segmentation_metadata call,
        # ... even if I add sleep and etc.
        if self.dat.segmentation_metadata is not None:
            dict_of_saving_callbacks = {
                'segmentation_metadata': self.dat.segmentation_metadata.overwrite_original_detection_file,
                'tracklets': self.dat.tracklet_annotator.save_manual_matches_to_disk,
            }
        else:
            dict_of_saving_callbacks = {}

        if self.manualNeuronNameEditor is not None:
            dict_of_saving_callbacks['manual_ids'] = self.manualNeuronNameEditor.save_df_to_disk
        if self.manualNeuropalNeuronNameEditor:
            dict_of_saving_callbacks['neuropal_ids'] = self.manualNeuropalNeuronNameEditor.save_df_to_disk
        progress = QProgressDialog("Saving to disk, you may quit when finished", None,
                                   0, len(dict_of_saving_callbacks), self)
        progress.setWindowModality(Qt.WindowModal)

        import time
        all_flags, errors = {}, {}
        for i, (name, callback) in enumerate(dict_of_saving_callbacks.items()):
            progress.setValue(i)
            try:
                flag = callback()
            except Exception as e:  # The other steps should still be saved
                self.logger.error(f"Failed to save {name} to disk (other steps should succeed): {e}", exc_info=True)
                flag = False
                errors[name] = e
            all_flags[name] = flag
            # Sleep to make sure that the progress bar is updated
            time.sleep(0.1)
        # Some of the saving steps use threads, so wait for them to finish
        if len(all_flags) == 0:
            self.logger.error("No saving steps were attempted!")
            self.logger.error("If this is a NWB project, then modifications cannot be saved yet!")
            return True

        with self.dat.tracklet_annotator.saving_lock:
            # Set any None values to True; this means nothing was done
            all_flags = {k: v if v is not None else True for k, v in all_flags.items()}
            if not all(all_flags.values()):
                self.logger.error("Failed to save at least one step to disk!")
                self.logger.error(f"'False' means failed step: {all_flags}")
                self.logger.error("Please try again, or ctrl-c to fully quit (if this was expected)")
            else:
                self.logger.info("================================================================")
                self.logger.info("Saving successful!")
                self.logger.info("================================================================")
            progress.setValue(len(all_flags))
        failed = {name: errors.get(name) for name, flag in all_flags.items() if not flag}
        if not self.load_tracklets:
            # Is written each time, also if there are no changes: often only the owner of the project can do that
            failed.pop('segmentation_metadata', None)
        return len(failed) == 0 or self._warn_about_failed_saving(failed, is_closing)

    def _warn_about_failed_saving(self, failed: Dict[str, Optional[Exception]], is_closing: bool) -> bool:
        """
        Parameters
        ----------
        failed: name of the step -> error, if known
        is_closing: if the user should decide whether to quit without saving

        Returns
        -------
        True if the user wants to quit
        """
        editors = {'manual_ids': self.manualNeuronNameEditor, 'neuropal_ids': self.manualNeuropalNeuronNameEditor}
        message = ["Not everything was saved!"]
        for name, error in failed.items():
            if name not in editors:
                message.append(f"The {name.replace('_', ' ')} could not be saved: {error or 'see the terminal'}")
                continue
            editor = editors[name]
            message.append(f"The neuron names could not be saved in\n{editor.filename}")
            if error is None or isinstance(error, PermissionError):
                message.append("Is this file open in another program, e.g. Excel? Close it there, and save again.")
            else:
                message.append(f"The reason is: {error}")
            if editor.write_unsaved_copy():
                message.append(f"The names are also in {editor.unsaved_filename.name}. If you quit now, you can restore "
                               f"them the next time you open this project.")
            else:
                message.append("They could not be saved in another file either. If you quit now, your changes are lost!")
        if not is_closing:
            QtWidgets.QMessageBox.warning(self, "Not everything was saved", '\n\n'.join(message))
            return False
        message.append("Do you want to quit anyway?")
        options = QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No
        choice = QtWidgets.QMessageBox.warning(self, "Not everything was saved", '\n\n'.join(message), options,
                                               QtWidgets.QMessageBox.No)
        return choice == QtWidgets.QMessageBox.Yes

    def clear_current_segmentations(self):
        self.remove_layer_of_candidate_segmentation()
        self.dat.tracklet_annotator.clear_currently_selected_segmentations()

    def initialize_track_layers(self):
        if self.dat.final_tracks is None:
            return
        point_layer_data, track_layer_data = self.get_track_data()

        # A ring around the selected neuron, also if other neurons are in front of it
        points_opt = dict(symbol='disc', size=18, face_color='transparent', edge_color='white', edge_width=0.12,
                          blending='translucent_no_depth')
        # Note: the 'final_track' layer is used for visualization as well, e.g. zooming to a neuron
        self.viewer.add_points(point_layer_data, name="final_track", out_of_slice_display=False, **points_opt,
                               visible=False)
        self._update_track_of_point(track_layer_data)
        self.zoom_using_current_neuron_or_tracklet()

        layer_to_add_callback = self.raw_seg_layer
        if layer_to_add_callback is not None and self.load_tracklets:
            added_segmentation_callbacks = [
                self.update_segmentation_status_label,
                self.toggle_highlight_selected_neuron
            ]
            added_tracklet_callbacks = [
                self.change_tracklets_from_click,
                self.set_segmentation_layer_invisible
            ]
            select_neuron_callback = self.select_neuron
            self.dat.tracklet_annotator.connect_tracklet_clicking_callback(
                layer_to_add_callback,
                self.viewer,
                added_segmentation_callbacks=added_segmentation_callbacks,
                added_tracklet_callbacks=added_tracklet_callbacks,
                select_neuron_callback=select_neuron_callback
            )
            self.update_neuron_in_tracklet_annotator()

    def add_neuron_selection_callback(self, neuropal=False):
        layer_to_add_callback = self.neuropal_seg_layer if neuropal else self.colored_seg_layer
        if layer_to_add_callback is None:
            return
        buttons = (3,) if neuropal else (1, 2, 3)

        @layer_to_add_callback.mouse_drag_callbacks.append
        def on_click(layer, event):
            modifiers = {m.name.lower() for m in event.modifiers}
            if event.button not in buttons or 'shift' in modifiers:
                return
            neuron_name = self._get_info_of_clicked_on_neuron(layer, event)
            if neuron_name is None:
                return

            if event.button == 1 and modifiers == {'control'}:
                if self.manualNeuronNameEditor is None:
                    show_warning("The table of neuron names is not open, so IDs can't be changed.")
                    return
                accepted, message = self.manualNeuronNameEditor.accept_suggested_id(neuron_name)
                (show_info if accepted else show_warning)(message)
            elif event.button == 1:
                self.select_neuron(neuron_name)
            elif event.button == 2:
                self.changeReferenceTrace.setCurrentText(neuron_name)
            else:  # Middle click
                editor = self.manualNeuropalNeuronNameEditor if neuropal else self.manualNeuronNameEditor
                if modifiers == {'control'}:
                    if editor is not None and editor.mark_neuron_invalid(neuron_name):
                        show_info(f"Marked {neuron_name} invalid in {layer.name}.")
                    else:
                        show_warning(f"Cannot edit Notes for {neuron_name} in {layer.name}.")
                elif editor is not None:
                    editor.jump_focus_to_neuron(neuron_name)

    def _get_info_of_clicked_on_neuron(self, layer, event):
        # Get the index of the clicked segmentation

        # Get information about clicked-on neuron
        seg_index = layer.get_value(
            position=event.position,
            view_direction=event.view_direction,
            dims_displayed=event.dims_displayed,
            world=True
        )
        if seg_index is None or seg_index == 0:
            self.logger.debug("Clicked on background, not a neuron")
            return None

        # The segmentation index should be the same as the name
        neuron_name = int2name_neuron(seg_index)
        self.logger.debug(f"Clicked on segmentation {seg_index}, corresponding to {neuron_name},"
                          f" with button {event.button}")
        return neuron_name

    def connect_napari_callbacks(self):
        viewer = self.viewer

        # I think this callback is actually triggered twice
        @viewer.dims.events.current_step.connect
        def update_slider(event):
            self.time_changed_callbacks()

    def initialize_shortcuts(self):
        """Binds all keys in keyboard_shortcuts, also in each layer: napari would use its own shortcuts of the selected
        layer first (e.g. 1 to erase in a segmentation)"""
        def make_shortcut(method_name, kwargs, description, is_available):
            def shortcut(viewer):
                if is_available:
                    getattr(self, method_name)(**kwargs)
                else:
                    show_warning("This key only works for correcting tracklets. To use it, open the trace explorer with "
                                 "--load_tracklets")
            shortcut.__doc__ = description
            return shortcut

        shortcuts = {key: make_shortcut(method_name, kwargs, description, self.load_tracklets or title != "Tracklets")
                     for title, rows in self.keyboard_shortcuts.items() for key, description, method_name, kwargs in rows}

        def bind_all(viewer_or_layer):
            for key, shortcut in shortcuts.items():
                viewer_or_layer.bind_key(key, shortcut, overwrite=True)

        for target in [self.viewer, *self.viewer.layers]:
            bind_all(target)
        self.viewer.layers.events.inserted.connect(lambda event: bind_all(event.value))

    def show_all_shortcuts(self):
        """Opens a window with all shortcuts. The user can keep it open while working"""
        if self.shortcutsWindow is None:
            self.shortcutsWindow = QtWidgets.QDialog(self)
            self.shortcutsWindow.setWindowTitle("Keyboard and mouse shortcuts")
            text = QtWidgets.QTextBrowser()
            text.setHtml(self._shortcuts_as_html())
            QtWidgets.QVBoxLayout(self.shortcutsWindow).addWidget(text)
            self.shortcutsWindow.resize(750, min(900, QApplication.primaryScreen().availableGeometry().height() - 40))
        self.shortcutsWindow.show()
        self.shortcutsWindow.raise_()

    def _unavailable_shortcuts(self) -> List[str]:
        """Parts of the titles and descriptions of shortcuts that do nothing in this project, or as the GUI was opened"""
        unavailable = []
        if not self.load_tracklets:
            unavailable += ["Tracklets", "layer Raw segmentation"]
        if self.neuropal_seg_layer is None:
            unavailable.append("Neuropal segmentation")
        if self.manualNeuronNameEditor is None or self.manualNeuronNameEditor.suggestions is None:
            unavailable += ["Accept the suggested ID", "Suggested IDs"]
        return unavailable

    def _shortcuts_as_html(self) -> str:
        html = ["<p>The keyboard shortcuts work in the napari window, not in the table of neuron names. "
                "On a Mac, use Cmd instead of Ctrl.</p>"]
        tables = {title: [(key.replace('-', ' + ').title(), description) for key, description, _, _ in shortcuts]
                  for title, shortcuts in self.keyboard_shortcuts.items()}
        unavailable = self._unavailable_shortcuts()
        for title, rows in [*self.mouse_shortcuts.items(), *tables.items()]:
            if any(text in title for text in unavailable):
                continue
            rows = [row for row in rows if not any(text in row[1] for text in unavailable)]
            # One row for keys that do the same, e.g. 1 to 4
            keys = {}
            for key, description in rows:
                keys.setdefault(description, []).append(key)
            cells = [f"<tr><td width='200'><b>{', '.join(k)}</b></td><td>{description}</td></tr>"
                     for description, k in keys.items()]
            html.append(f"<h3>{title}</h3><table cellpadding='3'>{''.join(cells)}</table>")
        return ''.join(html)

    @property
    def max_time(self):
        return self.dat.num_frames - 1

    def zoom_next(self, viewer=None, dt=1):
        change_viewer_time_point(self.viewer, dt=dt, a_max=self.max_time)
        # self.time_changed_callbacks()

    def zoom_previous(self, viewer=None, dt=1):
        change_viewer_time_point(self.viewer, dt=-dt, a_max=self.max_time)
        # self.time_changed_callbacks()

    def zoom_last_time_point(self, viewer=None):
        t_target = self.last_time_point
        print(f"Trying to jump to {t_target}")
        print(self.last_time_point, self.current_time_point_before_callback, self.t)
        change_viewer_time_point(self.viewer, t_target=t_target, a_max=self.max_time)
        # self.time_changed_callbacks()

    def save_time_as_shortcut(self, i, viewer=None):
        self.dict_of_saved_times[i] = self.t

    def jump_time_using_shortcut(self, i, viewer=None):
        t_target = self.dict_of_saved_times.get(i, None)
        if t_target is not None:
            change_viewer_time_point(self.viewer, t_target=t_target, a_max=self.max_time)

    def zoom_to_next_nan(self, viewer=None):
        y_on_plot = self.y_min_max_on_plot[0]  # Don't need both min and max
        if len(y_on_plot) == 0:
            return
        t_old = self.t
        if np.isnan(y_on_plot[t_old]):
            print("Already on nan point; not moving")
            return
        for i in range(t_old+1, len(y_on_plot)):
            if np.isnan(y_on_plot[i]):
                t_target = i
                change_viewer_time_point(self.viewer, t_target=t_target - 1)
                break
        else:
            print("No nan point found; not moving")
        # self.time_changed_callbacks()

    def zoom_to_next_conflict(self, viewer=None):
        t, conflict_neuron = self.dat.tracklet_annotator.time_of_next_conflict(i_start=self.t)

        if conflict_neuron is not None:
            change_viewer_time_point(self.viewer, t_target=t)
        else:
            print("No conflict point found; not moving")
        # self.time_changed_callbacks()

    def zoom_to_end_of_current_tracklet(self, viewer=None):
        t = self.dat.tracklet_annotator.end_time_of_current_tracklet()
        if t is not None:
            change_viewer_time_point(self.viewer, t_target=t)
        else:
            print("No tracklet selected; not zooming")
        # self.time_changed_callbacks()

    def zoom_to_next_ground_truth_conflict(self):
        if self.dat.tracklet_annotator.gt_mismatches is None:
            self.logger.warning("No ground truth found; button not functional")
            return
        neuron_name = self.changeNeuronDropdown.currentText()
        remaining_mismatches = self.dat.tracklet_annotator.gt_mismatches[neuron_name]
        if len(remaining_mismatches) == 0:
            print("This neuron has no remaining conflicts")
            return
        else:
            t, tracklet_name, model_mismatch, gt_mismatch = remaining_mismatches[0]

        # Zoom to the conflict
        self.logger.info(f"Jumped to conflict at t={t} on {neuron_name} and {tracklet_name} "
                         f"with incorrect match: {model_mismatch} and correct match: {gt_mismatch}")
        change_viewer_time_point(self.viewer, t_target=t)
        self.select_neuron(neuron_name)
        self.zoom_using_current_neuron_or_tracklet()
        # Also display the incorrect match
        # incorrect_match = self.dat.napari_tracks_layer_of_single_neuron_match(neuron_name, t)
        this_pair = self.dat.raw_matches[(t, t + 1)]
        incorrect_match_tracks = this_pair.napari_tracks_of_matches([model_mismatch])
        correct_match_tracks = this_pair.napari_tracks_of_matches([gt_mismatch])
        if incorrect_match_tracks:
            # Manually rescale z
            z_scale = self.dat.physical_unit_conversion.zimmer2physical_fluorescence_single_column

            incorrect_match_tracks = np.array(incorrect_match_tracks)
            incorrect_match_tracks = z_scale(incorrect_match_tracks, which_col=2)
            correct_match_tracks = np.array(correct_match_tracks)
            correct_match_tracks = z_scale(correct_match_tracks, which_col=2)

            opt = dict(tail_width=10, head_length=0)
            self.viewer.add_tracks(incorrect_match_tracks, name="Incorrect model match", colormap='hsv', **opt)
            self.viewer.add_tracks(correct_match_tracks, name="GT match", colormap='twilight', **opt)
        else:
            self.logger.warning("Did not find match")

    def select_neuron(self, neuron_name):
        # This runs all the callbacks that happen when a neuron is selected
        self.changeNeuronDropdown.setCurrentText(neuron_name)

    def resolve_current_ground_truth_conflict(self):
        # if self.dat.tracklet_annotator.gt_mismatches is None:
        #     self.logger.warning("No ground truth found; button not functional")
        #     return
        neuron_name = self.changeNeuronDropdown.currentText()
        mismatches = self.dat.tracklet_annotator.gt_mismatches
        if len(mismatches[neuron_name]) == 0:
            self.logger.info(f"No more conflicts on neuron {neuron_name}")
        else:
            t, tracklet_name, _, _ = self.dat.tracklet_annotator.gt_mismatches[neuron_name].pop(0)
            self.logger.debug(f"Resolved conflict at t={t} on {neuron_name} and {tracklet_name}")
            self.logger.info(f"Resolved conflict; {sum(map(len, mismatches.values()))} mismatches remaining")

        # Unclear why, but multiple calls are necessary
        self.remove_match_layers()
        self.remove_match_layers()

    def remove_match_layers(self):
        for layer in self.viewer.layers:
            if 'match' in layer.name:
                self.viewer.layers.remove(layer)

    def zoom_to_start_of_current_tracklet(self, viewer=None):
        t = self.dat.tracklet_annotator.start_time_of_current_tracklet()
        if t is not None:
            change_viewer_time_point(self.viewer, t_target=t)
        else:
            print("No tracklet selected; not zooming")
        # self.time_changed_callbacks()

    def split_current_tracklet_keep_right(self):
        """
        Splits the current tracklet, updating the tracklet database.
        Keeps the right (future) half as selected in the gui, and removes old tracklet napari layer
        Also updates the subplot that displays all the tracklets

        Only difference between this and split_current_tracklet_keep_left:
            Splits at self.t vs. self.t+1
        """
        self.logger.debug("USER: split tracklet keep right")
        if self.changeTraceTrackletDropdown.currentText() == 'tracklets':
            self.remove_napari_layer_of_current_tracklet()
            # which_tracklets_to_update = self.subplot_update_dict_for_tracklet_modification()
            # Note that this function gives a log message if it fails
            successfully_split = self.dat.tracklet_annotator.split_current_tracklet(self.t,
                                                                                    set_right_half_to_current=True)
            if successfully_split:
                self.post_split_save_to_neuron_and_reselect()
        else:
            print(f"{self.changeTraceTrackletDropdown.currentText()} mode, so this option didn't do anything")

    def post_split_save_to_neuron_and_reselect(self):
        # Automatically save the current half to the neuron, if possible
        current_tracklet_name = self.dat.tracklet_annotator.current_tracklet_name
        self.save_current_tracklet_to_neuron(do_callback=False)
        # Reselect the tracklet, because it is removed when saved by default
        self.dat.tracklet_annotator.set_current_tracklet(current_tracklet_name)
        self.add_napari_layer_of_current_tracklet()
        # post_split_dict = self.subplot_update_dict_for_tracklet_modification()
        # which_tracklets_to_update.update(post_split_dict)
        self.tracklet_updated_psuedo_event()

    def split_current_tracklet_keep_left(self):
        """
        Splits the current tracklet, updating the tracklet database.
        Keeps the right (future) half as selected in the gui, and removes old tracklet napari layer
        Also updates the subplot that displays all the tracklets

        Only difference between this and split_current_tracklet_keep_right:
            Splits at self.t vs. self.t+1
        Returns
        -------

        """
        self.logger.debug("USER: split tracklet keep left")
        if self.changeTraceTrackletDropdown.currentText() == 'tracklets':
            self.remove_napari_layer_of_current_tracklet()
            # which_tracklets_to_update = self.subplot_update_dict_for_tracklet_modification()
            # Note that this function gives a log message if it fails
            successfully_split = self.dat.tracklet_annotator.split_current_tracklet(self.t + 1,
                                                                                    set_right_half_to_current=False)
            if successfully_split:
                self.post_split_save_to_neuron_and_reselect()
        else:
            print(f"{self.changeTraceTrackletDropdown.currentText()} mode, so this option didn't do anything")

    def clear_current_tracklet(self):
        self.logger.debug("USER: clear current tracklet")
        self.remove_napari_layer_of_current_tracklet()
        # current_tracklet_name = f"{self.dat.tracklet_annotator.current_tracklet_name}_current"
        self.dat.tracklet_annotator.clear_current_tracklet()
        self.tracklet_updated_psuedo_event()
        # self.tracklet_updated_psuedo_event(which_tracklets_to_update={current_tracklet_name: 'remove'})

    def toggle_raw_segmentation_layer(self):
        self._toggle_layer(self.raw_seg_layer)

    def toggle_colored_segmentation_layer(self):
        layer = self.colored_seg_layer
        if layer is not None:
            self._toggle_layer(layer)

    def toggle_neuropal_segmentation_layer(self):
        layer = self.neuropal_seg_layer
        if layer is not None:
            self._toggle_layer(layer)

    def toggle_neuron_ids(self):
        self.neuron_id_layer.visible = not self.neuron_id_layer.visible
        # self._toggle_layer(self.neuron_id_layer)

    def toggle_manual_ids(self):
        self.get_manual_id_layer().visible = not self.get_manual_id_layer().visible

    def _toggle_layer(self, layer):
        # The layer can be hidden although it is selected, e.g. after selecting a tracklet
        if self.viewer.layers.selection.active == layer and layer.visible:
            self.viewer.layers.selection.clear()
            layer.visible = False
        else:
            self.viewer.layers.selection.clear()
            self.viewer.layers.selection.add(layer)
            layer.visible = True

    def save_current_tracklet_to_neuron(self, do_callback=True):
        self.logger.debug("USER: save current tracklet to neuron")
        if self.changeTraceTrackletDropdown.currentText() == 'tracklets':
            tracklet_name = self.dat.tracklet_annotator.save_current_tracklet_to_current_neuron()
            if tracklet_name:
                self.remove_napari_layer_of_current_tracklet(tracklet_name)
                # which_tracklets_to_update = self.get_dict_for_tracklet_save(tracklet_name)
                if do_callback:
                    self.tracklet_updated_psuedo_event()
        else:
            print(f"{self.changeTraceTrackletDropdown.currentText()} mode, so this option didn't do anything")

    def save_segmentation_to_tracklet(self):
        # If successful, this also calls the tracklet callbacks, i.e. updates the plot and hides the segmentation
        flag = self.dat.tracklet_annotator.attach_current_segmentation_to_current_tracklet()
        self.logger.debug(f"USER: save single segmentation with outcome: {flag}")

    def delete_segmentation_from_tracklet(self):
        flag = self.dat.tracklet_annotator.delete_current_segmentation_from_tracklet()
        self.logger.debug(f"USER: delete single segmentation with outcome: {flag}")
        if flag:
            # Do callbacks because the tracklet annotator assumes I'm changing tracklets
            self.modify_current_tracklet()
            self.set_segmentation_layer_invisible()

    def remove_napari_layer_of_current_tracklet(self, layer_name=None):
        if layer_name is None:
            layer_name = self.dat.tracklet_annotator.current_tracklet_name
        if layer_name is not None and layer_name in self.viewer.layers:
            self.viewer.layers.remove(layer_name)

    def remove_all_tracklet_napari_layers(self):
        to_remove = [layer for layer in self.viewer.layers if 'tracklet_' in layer.name]
        for layer in to_remove:
            self.viewer.layers.remove(layer)

    def add_napari_layer_of_current_tracklet(self, layer_name=None):
        if layer_name is None:
            layer_name = self.dat.tracklet_annotator.current_tracklet_name
        if layer_name is not None and layer_name not in self.viewer.layers:
            self.dat.tracklet_annotator.add_current_tracklet_to_viewer(self.viewer)

    def remove_layer_of_candidate_segmentation(self, layer_name='Candidate_mask'):
        if layer_name is not None and layer_name in self.viewer.layers:
            self.viewer.layers.remove(layer_name)

    def print_tracklets(self):
        print(self.dat.tracklet_annotator.current_status_string())

    def remove_time_conflicts(self):
        conflicting_names = self.dat.tracklet_annotator.remove_tracklets_with_time_conflicts()
        # which_tracklets_to_update = {name: 'remove' for name in conflicting_names}
        # self.tracklet_updated_psuedo_event(which_tracklets_to_update=which_tracklets_to_update)
        self.tracklet_updated_psuedo_event()

    def remove_tracklet_from_all_matches(self):
        tracklet_name = self.dat.tracklet_annotator.remove_tracklet_from_all_matches()
        self.update_tracklet_status_label()
        # which_tracklets_to_update = {tracklet_name: 'remove'}
        self.tracklet_updated_psuedo_event()

    def remove_all_tracklets_after_current_time(self):
        # Just clear and update the entire plot because this should be rare and a huge change
        t = self.t
        self.dat.tracklet_annotator.remove_all_tracklets_after_time(t)
        self.tracklet_updated_psuedo_event()

    @cached_property
    def y_min_max_on_plot(self):
        """
        Return the min and max, because there could be overlapping lines in tracklet mode

        If there are no lines, return empty list

        In trace mode, returns the single line self.y_trace_mode twice

        Returns
        -------

        """
        if self.changeTraceTrackletDropdown.currentText() == 'tracklets':
            y_on_plot = [line.get_ydata() for line in self.static_ax.lines]
            if len(y_on_plot) == 0 or (len(y_on_plot) == 1 and len(y_on_plot[0]) == 2):
                # Empty neuron!
                print("No data found")
                return []
            proper_len = len(y_on_plot[0])  # Have to remove the time line!
            y_on_plot = [y for y in y_on_plot if len(y) == proper_len]
            # I expect to see RuntimeWarnings in this block
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                y_on_plot_min = np.nanmin(np.vstack(y_on_plot), axis=0)
                y_on_plot_max = np.nanmax(np.vstack(y_on_plot), axis=0)
        else:
            y_on_plot_min = self.y_trace_mode
            y_on_plot_max = self.y_trace_mode
        return y_on_plot_min, y_on_plot_max

    def init_universal_subplot(self):
        # Note: this causes a hang when the main window is closed, even though I'm trying to set the parent
        self.mpl_widget = PlotQWidget()
        self.static_ax = self.mpl_widget.canvas.fig.subplots()
        self.reference_ax = self.static_ax.twinx()
        self.main_subplot_xlim = [0, self.dat.num_frames]
        
        # Connect clicking to a time change
        # https://matplotlib.org/stable/users/event_handling.html
        on_click = lambda event: self.on_subplot_click(event)
        cid = self.mpl_widget.canvas.mpl_connect('button_press_event', on_click)
        self.connect_time_line_callback()

    def init_subplot_post_clear(self):
        # Recreate the time line, but make sure the references are removed
        if self.time_line is not None:
            self.time_line.remove()
            del self.time_line
        # Animated: can be moved without drawing the entire plot, see PlotQWidget
        time_line_options = dict(self.calculate_time_line_options(), animated=True)
        self.logger.debug(f"Initializing subplot post clear with time line: {time_line_options}")
        try:
            self.time_line = self.static_ax.axvline(**time_line_options)
        except (ValueError, LinAlgError) as e:
            self.logger.warning(f"Error creating time line: {e}; creating it anyway")
            # Use dummy y values; somehow this crash is related to being unable to set the y values
            # Something about an un-invertable matrix
            time_line_options['ymin'] = 0
            time_line_options['ymin'] = 1
            try:
                self.time_line = self.static_ax.axvline(**time_line_options)
            except (ValueError, LinAlgError) as e:
                # If it doesn't work the second time, just give up
                self.logger.warning(f"Error creating time line: {e}; giving up")
                self.time_line = None

        # Try to preserve the xlimits
        if self.changeTraceTrackletDropdown.currentText() == 'traces':
            self.static_ax.set_ylabel(self.changeChannelDropdown.currentText())
        else:
            self.static_ax.set_ylabel(self.changeTraceCalculationDropdown.currentText())
        self.color_using_behavior()
        if self.current_subplot_xlim is not None:
            self.static_ax.set_xlim(self.current_subplot_xlim)
        else:
            self.static_ax.set_xlim(self.main_subplot_xlim)
        self.subplot_is_initialized = True

    def initialize_trace_subplot(self):
        self.update_stored_trace_time_series()
        # If there is already a trace line, just empty it
        self.trace_line = self.static_ax.plot(self.tspan, self.y_trace_mode)[0]
        self.add_or_remove_tracking_outliers()
        # If there is already a reference line, just empty it
        if self.reference_line is not None:
            self.remove_reference_line()
        else:
            self.reference_line = self.reference_ax.plot([], color='tab:orange')[0]  # Initialize an empty line
        self.invalidate_y_min_max_on_plot()

    def initialize_tracklet_subplot(self):
        # Designed for traces, but reuse
        field_to_plot = self.changeTraceCalculationDropdown.currentText()
        # self.update_stored_time_series(field_to_plot)
        self.tracklet_lines = {}
        self.update_stored_tracklets_for_plotting()
        marker_opt = self.get_marker_opt()
        for name, y in self.y_tracklets_dict.items():
            new_line = self._plot_tracklet_line(y[field_to_plot], **marker_opt)
            self.add_tracklet_to_cache(new_line, name)
        self.update_neuron_in_tracklet_annotator()
        self.invalidate_y_min_max_on_plot()

    def add_or_remove_tracking_outliers(self):
        """
        Wrapper around add_tracking_outliers_to_plot and remove_tracking_outliers_on_plot

        Switches based on the checkbox

        Returns
        -------

        """
        if self.ppcaOutlierOverlayCheckbox.isChecked():
            self.logger.debug("Adding tracking outliers")
            self.add_tracking_outliers_to_plot()
        else:
            self.logger.debug("Removing tracking outliers")
            self.remove_tracking_outliers_from_plot()
        self.draw_subplot()

    def update_neuron_id_strings_in_layer(self, original_name: Union[list, str], old_name: Union[list, str],
                                          new_name: Union[list, str], neuropal=False):
        """
        Modify the layer properties to change the displayed name of one or several neurons (across all time)

        Parameters
        ----------
        original_name
        old_name
        new_name

        Returns
        -------

        """
        if not isinstance(original_name, list):
            original_name, old_name, new_name = [original_name], [old_name], [new_name]
        assert len(original_name) == len(new_name), "Must have the same number of old and new names"
        for original, old, new in zip(original_name, old_name, new_name):
            self.logger.info(f"Changing neuron name {old} to {new} (original name: {original})"
                             f"{' in neuropal layer' if neuropal else ''}")

        # The layer has one label per neuron and time point, i.e. often more than 100000. The user waits for this, so do
        # not loop over them. Because the old name may have been blank, we need to use the automatic labels for indexing
        id_layer = self.get_manual_id_layer(neuropal=neuropal)
        new_labels = _values_of_labels(id_layer, dict(zip(original_name, new_name)))
        rows_to_change = new_labels.notna()

        # We need to change the features dataframe, not the properties dict
        id_layer.features.loc[rows_to_change, 'custom_label'] = new_labels[rows_to_change]
        id_layer.refresh_text()

    def add_tracking_outliers_to_plot(self):
        # TODO: will improperly jump to selected tracklets when added; should be able to loop over self.tracklet_lines

        self.remove_tracking_outliers_from_plot()
        flags = self.dat.ppca_flags_for_channel(self.current_trace_channel)
        neuron_name = self.changeNeuronDropdown.currentText()
        if neuron_name not in flags or len(flags) != len(self.tspan):
            return
        outlier_ind = flags[neuron_name].to_numpy()
        if not outlier_ind.any():
            return
        x = np.array(self.tspan)[outlier_ind]
        # Take the upper line, if there are multiple overlapping lines... but there shouldn't be
        y = self.y_min_max_on_plot[1]
        y = y[outlier_ind[:len(y)]]

        self.outlier_line = self.static_ax.plot(x, y, 'o', color='tab:red')[0]
        self.logger.debug(f"Successfully added {len(x)} tracking outliers to plot")
        self.logger.debug(f"Max: {np.nanmax(y)}, min: {np.nanmin(y)}")

    def remove_tracking_outliers_from_plot(self):
        if self.outlier_line is not None:
            self.outlier_line.remove()
            del self.outlier_line
            self.outlier_line = None

    def on_subplot_click(self, event):
        t = event.xdata
        change_viewer_time_point(self.viewer, t_target=t)
        # self.time_changed_callbacks()

    def change_trace_tracklet_mode(self):
        current_mode = self.changeTraceTrackletDropdown.currentText()

        print(f"Changed mode to: {current_mode}")
        self.static_ax.clear()
        # Only show z coordinate for now

        self.changeTraceCalculationDropdown.clear()
        # Note: Setting the value of changeTraceCalculationDropdown updates the subplot
        self._disable_callbacks = True
        if current_mode == 'tracklets':
            self._set_neuron_choices(sorted(self.dat.tracklet_annotator.combined_global2tracklet_dict))
            self.changeTraceCalculationDropdown.addItems(self.tracklet_mode_calculation_options)
            self.changeTraceCalculationDropdown.setCurrentText('z')
            self.changeReferenceTrace.setCurrentText('None')
        elif current_mode == 'traces':
            self._set_trace_choices()
        self._disable_callbacks = False
        if self.current_neuron_name != self.changeNeuronDropdown.currentText():
            self._sync_selected_neuron()

        self.initialize_trace_or_tracklet_subplot()
        # Not just updating the data because we fully cleared the axes
        self.invalidate_y_min_max_on_plot()  # Force invalidation, so it is recalculated
        self.init_subplot_post_clear()
        self.finish_subplot_update_and_draw()

    def initialize_trace_or_tracklet_subplot(self):
        if not self.subplot_is_initialized:
            self.init_universal_subplot()

        # This middle block will be called when the mode is switched
        if self.changeTraceTrackletDropdown.currentText() == 'tracklets':
            self.logger.debug("Initializing tracklet mode")
            self.initialize_tracklet_subplot()
        elif self.changeTraceTrackletDropdown.currentText() == 'traces':
            self.logger.debug("Initializing trace mode")
            self.initialize_trace_subplot()

        if not self.subplot_is_initialized:
            self.init_subplot_post_clear()
            # Finally, add the traces to napari
            self.plot_dock = self.viewer.window.add_dock_widget(self.mpl_widget, area='bottom')
        # Additional annotations
        self.add_or_remove_tracking_outliers()
        self.finish_subplot_update_and_draw()

    def update_trace_or_tracklet_subplot(self, dropdown_ind=None,
                                         preserve_xlims=True, which_tracklets_to_update=None):
        """
        Update the trace or tracklet subplot, depending on the current mode

        Parameters
        ----------
        dropdown_ind
        preserve_xlims
        which_tracklets_to_update

        Returns
        -------

        """
        if self._disable_callbacks:
            return
        if self.changeTraceCalculationDropdown.currentText() == "":
            # Assume it has just been cleared, and wait
            return

        if self.changeTraceTrackletDropdown.currentText() == 'tracklets':
            self.update_tracklet_subplot(preserve_xlims, which_tracklets_to_update=which_tracklets_to_update)
        elif self.changeTraceTrackletDropdown.currentText() == 'traces':
            self.update_trace_subplot()
        else:
            raise ValueError

    def update_trace_subplot(self):
        """
        Update the trace subplot, assuming that the mode is currently set to traces

        Returns
        -------

        """
        if not self.changeTraceTrackletDropdown.currentText() == 'traces':
            print("Currently on tracklet setting, so this option didn't do anything")
            return
        self.update_stored_trace_time_series()
        self.trace_line.set_ydata(self.y_trace_mode)
        self.update_reference_trace(force_draw=False)

        self.invalidate_y_min_max_on_plot()
        # Add additional annotations that change based on the y values
        self.add_or_remove_tracking_outliers()
        self.init_subplot_post_clear()
        self.finish_subplot_update_and_draw(preserve_xlims=True)

    def update_reference_trace(self, current_index=0, force_draw=True):
        """
        Extra arg to accept the unused arg passed to callbacks of comboboxes

        Parameters
        ----------
        current_index
        force_draw

        Returns
        -------

        """
        if self.changeTraceTrackletDropdown.currentText() == 'tracklets':
            ref_name = "None"
            print("Currently on tracklet setting, so not updating reference trace")
        else:
            ref_name = self.changeReferenceTrace.currentText()

        if ref_name == "None":
            # Reset line
            # self.static_ax.lines.remove(self.reference_line)
            self.remove_reference_line()

            if force_draw:
                self.logger.debug("USER: force draw of reference line")
                # For some reason, just the second call doesn't properly delete the line
                self.update_trace_subplot()
                self.finish_subplot_update_and_draw(preserve_xlims=True)
        else:
            # Plot other trace
            t, y = self.calculate_trace(trace_name=ref_name)
            self.reference_line.set_data(t, y)
            self.reference_line.set_visible(True)
            # self.reference_line.set_ydata(y)
            if force_draw:
                self.finish_subplot_update_and_draw(preserve_xlims=True)

    def remove_reference_line(self):
        # self.reference_line.set_data([], [])
        if self.reference_line is not None:
            self.reference_line.set_visible(False)

    def get_subplot_title(self):
        ref_name = self.changeReferenceTrace.currentText()
        red_green_or_ratio = self.changeChannelDropdown.currentText()
        integration_or_not = self.changeTraceCalculationDropdown.currentText()
        traces_or_tracklets = self.changeTraceTrackletDropdown.currentText()
        neuron_name = self.changeNeuronDropdown.currentText()
        # Convert to custom IDs, if they exist
        if self.manualNeuronNameEditor is not None:
            mapping = self.manualNeuronNameEditor.original2custom(remove_empty=True)
            ref_name = mapping.get(ref_name, ref_name)
            manual_id = mapping.get(neuron_name, neuron_name)
            if manual_id == neuron_name and neuron_name in self.confidence_of_suggested_ids:
                suggested = self.manualNeuronNameEditor.suggestions[neuron_name][0]
                confidence = self.confidence_of_suggested_ids[neuron_name]
                neuron_name = f"{neuron_name} (suggested ID: {suggested}, {confidence:.0f}% confident)"
            else:
                neuron_name = manual_id

        if traces_or_tracklets == 'tracklets':
            title = f"Tracklets for {neuron_name}"
        else:
            title = f"{neuron_name}: {red_green_or_ratio} ({integration_or_not})"
            if ref_name != "None":
                title = f"{title} with reference {ref_name}"

        return title

    def update_tracklet_subplot(self, preserve_xlims=True, which_tracklets_to_update=None):
        """
        Update the tracklet subplot, depending on the current mode

        Currently, all calls are made with which_tracklets_to_update=None, forcing a full update of the subplot

        Parameters
        ----------
        preserve_xlims
        which_tracklets_to_update

        Returns
        -------

        """
        if not self.changeTraceTrackletDropdown.currentText() == 'tracklets':
            print("Currently on traces setting, so this option didn't do anything")
            return

        # Enhancement: Only refresh this if it needs to be updated
        self.update_stored_tracklets_for_plotting()
        if preserve_xlims:
            self.current_subplot_xlim = self.static_ax.get_xlim()
        else:
            self.current_subplot_xlim = None
        marker_opt = self.get_marker_opt()
        current_tracklet_opt = dict(color='k', lw=3)

        field_to_plot = self.changeTraceCalculationDropdown.currentText()
        if which_tracklets_to_update is None:
            # Replot ALL tracklets, but keep the behavior shading, which takes longer to calculate
            for line in self.tracklet_lines.values():
                line.remove()
            self.tracklet_lines = {}
            self.static_ax.set_prop_cycle(None)  # Start with the first color again
            for name, y in tqdm(self.y_tracklets_dict.items(), leave=False):
                new_line = self._plot_tracklet_line(y[field_to_plot], **marker_opt)
                self.add_tracklet_to_cache(new_line, name)
            if self.current_tracklet is not None:
                y = self.current_tracklet[field_to_plot]
                new_line = self._plot_tracklet_line(y, **current_tracklet_opt, **marker_opt)
                line_name = f"{self.current_tracklet_name}_current"
                self.add_tracklet_to_cache(new_line, line_name)
            # Not a clear in the other branch
            self.init_subplot_post_clear()
        else:
            print(f"Updates: {which_tracklets_to_update}")
            for tracklet_name, type_of_update in which_tracklets_to_update.items():
                # If it is an already plotted (colored) tracklet
                if tracklet_name in self.tracklet_lines:
                    if type_of_update == 'remove' or type_of_update == 'replot':
                        self.remove_tracklet_from_plot_and_cache(tracklet_name)
                else:
                    if 'None' not in tracklet_name and '_current' not in tracklet_name:
                        logging.warning(f"Tried to modify {tracklet_name} on the subplot, but it wasn't found")
                        if type_of_update == 'replot':
                            # Do not allow replotting, because it would actually add a spurious line
                            type_of_update = ""
                # Should NOT be elif
                if type_of_update == 'plot' or type_of_update == 'replot':
                    # If it is an already plotted (colored) tracklet
                    y = self.y_tracklets_dict.get(tracklet_name, None)
                    extra_opt = dict()
                    if y is None:
                        if tracklet_name.endswith('_current'):
                            tracklet_name_exact = tracklet_name.replace("_current", "")
                            if tracklet_name_exact == self.current_tracklet_name:
                                y = self.current_tracklet
                                extra_opt = current_tracklet_opt

                    if y is None:
                        self.logger.debug(f"Tried to plot {tracklet_name}, but it wasn't found")
                        continue

                    new_line = self._plot_tracklet_line(y[field_to_plot], **extra_opt, **marker_opt)
                    self.add_tracklet_to_cache(new_line, tracklet_name)
        self.invalidate_y_min_max_on_plot()
        self.add_or_remove_tracking_outliers()

        # self.update_stored_time_series(field_to_plot)
        # print(f"Final tracklets on plot: {self.tracklet_lines.keys()}")
        # print(self.static_ax.lines)

        self.finish_subplot_update_and_draw(preserve_xlims=preserve_xlims)

    def _plot_tracklet_line(self, y: pd.Series, **opt):
        # Same line as y.plot(ax=self.static_ax), which also recalculates all axis ticks for every single line
        return self.static_ax.plot(y.index, y.to_numpy(), label=y.name, **opt)[0]

    def add_tracklet_to_cache(self, new_line, tracklet_name):
        self.tracklet_lines[tracklet_name] = new_line

    def remove_tracklet_from_plot_and_cache(self, tracklet_name):
        self.tracklet_lines[tracklet_name].remove()
        del self.tracklet_lines[tracklet_name]

    def invalidate_y_min_max_on_plot(self):
        if 'y_min_max_on_plot' in self.__dict__:
            del self.__dict__['y_min_max_on_plot']  # Force invalidation, so it is recalculated

    def get_marker_opt(self):
        if self.changeSubplotMarkerDropdown.currentText() == 'line':
            opt = dict(marker='')
        elif self.changeSubplotMarkerDropdown.currentText() == 'dots':
            opt = dict(marker='o')
        else:
            opt = {}
        return opt

    # def tracklet_updated_psuedo_event(self, which_tracklets_to_update=None):
    def tracklet_updated_psuedo_event(self):
        self.update_tracklet_status_label()
        self.update_zoom_options_for_current_tracklet()
        self.add_to_recent_tracklet_dropdown()
        self.update_trace_or_tracklet_subplot()
        # self.update_trace_or_tracklet_subplot(which_tracklets_to_update=which_tracklets_to_update)

    def update_tracklet_status_label(self):
        if self.dat.tracklet_annotator.current_neuron is None:
            update_string = "STATUS: No tracklet selected"
        else:
            if self.dat.tracklet_annotator.is_current_tracklet_confict_free:
                update_string = f"Selected: {self.dat.tracklet_annotator.current_tracklet_name}"
            else:
                types_of_conflicts = self.dat.tracklet_annotator.get_types_of_conflicts()
                update_string = f"Selected: {self.dat.tracklet_annotator.current_tracklet_name} " \
                                f"(Conflicts: {types_of_conflicts})"
        self.saveTrackletsStatusLabel.setText(update_string)

    def update_zoom_options_for_current_tracklet(self):
        tracklet_name = self.dat.tracklet_annotator.current_tracklet_name
        if tracklet_name and tracklet_name in self.viewer.layers:
            # Note that this should be called again if the layer is deleted
            self.zoom_opt['layer_name'] = self.dat.tracklet_annotator.current_tracklet_name
        else:
            # Set back to default
            self.zoom_opt['layer_name'] = 'final_track'

    def update_segmentation_status_label(self):
        if self.dat.tracklet_annotator.indices_of_original_neurons is None:
            update_string = "No segmentations selected"
        else:
            update_string = f"Selected segmentation(s): " \
                            f"{self.dat.tracklet_annotator.indices_of_original_neurons}"
        self.saveSegmentationStatusLabel.setText(update_string)

    def toggle_highlight_selected_neuron(self):
        self.dat.tracklet_annotator.toggle_highlight_selected_neuron(self.viewer)

    def center_on_selected_neuron(self):
        position = self.dat.tracklet_annotator.last_clicked_position
        # Only center if the last click was at the same time as the viewer
        if position is not None and position[0] == self.viewer.dims.current_step:
            zoom_using_viewer(position, self.viewer, zoom=None)

    def set_segmentation_layer_invisible(self):
        self.raw_seg_layer.visible = False

    def set_segmentation_layer_visible(self):
        self.raw_seg_layer.visible = True

    def set_segmentation_layer_do_not_show_selected_label(self):
        if self.raw_seg_layer is not None:
            self.raw_seg_layer.show_selected_label = False

    def time_changed_callbacks(self):
        # Check to make sure there was actually a change
        if self.current_time_point_before_callback != self.t:
            self.last_time_point = self.current_time_point_before_callback
            if self._idle_timer.isActive():
                self._idle_timer.start(1000)  # Not idle
            self.current_time_point_before_callback = self.t
            self.zoom_using_current_neuron_or_tracklet()
        self.set_segmentation_layer_do_not_show_selected_label()

    def finish_subplot_update_and_draw(self, title=None, preserve_xlims=True):
        if title is None:
            title = self.get_subplot_title()

        self.update_time_line()
        self.static_ax.set_title(title)
        print(f"Updating subplot with {len(self.static_ax.lines)} lines and title {title}")
        if preserve_xlims:
            self.static_ax.autoscale(axis='y')
            self.reference_ax.autoscale(axis='y')
        else:
            self.static_ax.autoscale(axis='both')
            self.reference_ax.autoscale(axis='both')
        try:
            self.static_ax.relim()
            self.reference_ax.relim()
        except np.linalg.LinAlgError:
            # Axes bbox not yet valid; limits will be set on next draw
            pass
        self.draw_subplot()
        y_min, y_max = self.y_min_max_on_plot
        self.logger.debug(f"Autoscaled axis: {np.nanmin(y_min)} and {np.nanmax(y_max)}")

    def update_subplot_title(self):
        """If the name of a neuron changed"""
        title = self.get_subplot_title()
        if self.static_ax.get_title() != title:
            self.static_ax.set_title(title)
            self.draw_subplot()

    def draw_subplot(self):
        # self.static_ax.update_params()
        self.mpl_widget.draw()
        # self.mpl_widget.canvas.draw()

    def connect_time_line_callback(self):
        viewer = self.viewer

        @viewer.dims.events.current_step.connect
        def update_time_line(event):
            self.update_time_line()

    def update_time_line(self):
        # Doesn't work if the time line needs to be initialized
        time_options = self.calculate_time_line_options()
        try:
            self.time_line.set_xdata(time_options['x'])
            # self.time_line.set_data(time_options[:2])
            self.time_line.set_color(time_options['color'])
        except AttributeError as e:
            # Sometimes a graphics error causes the time line to fail to be initialized; if so just ignore it
            self.logger.warning("Failed to update time line; probably a graphics error; ignoring it")
            self.logger.debug(f"Error when updating time line: {e}")
        self.mpl_widget.draw_animated_artists()

    @property
    def t(self):
        return self.viewer.dims.current_step[0]

    def calculate_time_line_options(self):
        t = self.t
        y_min, y_max = self.y_min_max_on_plot
        if len(y_min) == 0:
            return [t, t], [0, 30], 'r'
        # ymin, ymax = np.nanmin(y_min), np.nanmax(y_max)
        if t < len(y_min):
            self.tracking_is_nan = np.isnan(y_min[t])
        else:
            self.tracking_is_nan = True
        if self.tracking_is_nan:
            line_color = 'r'
        else:
            line_color = 'k'
        # print(f"Updating time line for t={t}, y[t] = {y[t]}, color={line_color}")
        # return [t, t], [ymin, ymax], line_color
        return dict(x=t, color=line_color)

    def update_stored_trace_time_series(self):
        t, y = self.calculate_trace()
        self.y_trace_mode: pd.Series = y
        self.tspan = t
        self._idle_timer.start(1000)

    def calculate_trace(self, trace_name=None) -> Tuple[List, pd.Series]:
        """
        Uses project_data class to calculate the trace for the current neuron, or the neuron specified by trace_name

        Can also calculate behaviors

        Parameters
        ----------
        trace_name

        Returns
        -------

        """
        if trace_name is None:
            trace_name = self.current_neuron_name

        if self.changeNeuronDropdown.findText(trace_name) >= 0:
            y = self._calculate_current_traces([trace_name])[trace_name]
            t = self.dat.x_for_plots
            # t, y = self.dat.calculate_traces(neuron_name=trace_name, **trace_opt)
        elif trace_name.startswith("custom:"):
            custom_name = trace_name.replace("custom:", "")
            if self.custom_timeseries is not None and not self.custom_timeseries.empty \
                    and custom_name in self.custom_timeseries.columns:
                y = self.custom_timeseries[custom_name]
                t = self.dat.x_for_plots
            else:
                self.logger.warning("Custom timeseries '%s' not found", custom_name)
                t = self.dat.x_for_plots
                y = pd.Series(np.zeros(len(t)), index=range(len(t)))
        else:
            # Assume it is a behavior name
            trace_opt = self.get_trace_opt()
            t, y = self.dat.calculate_behavior_trace(trace_name, **trace_opt)
        return t, y

    def get_trace_opt(self):
        channel = self.current_trace_channel
        calc_mode = self.changeTraceCalculationDropdown.currentText()
        min_confidence = None
        remove_outliers_activity = self.changeTraceOutlierCheckBox.isChecked()
        bleach_correct = self.changeBleachCorrectionCheckBox.isChecked()
        filter_mode = self.changeTraceFilteringDropdown.currentText()
        residual_mode = self.changeResidualModeDropdown.currentText()
        interpolate_nan = self.changeInterpolationModeDropdown.isChecked()
        nan_using_ppca_manifold = self.ppcaOutlierRemovalCheckbox.isChecked()
        if residual_mode != 'none':
            interpolate_nan = True
        trace_opt = dict(channel_mode=channel, calculation_mode=calc_mode,
                         remove_outliers=remove_outliers_activity,
                         filter_mode=filter_mode,
                         min_confidence=min_confidence,
                         bleach_correct=bleach_correct,
                         residual_mode=residual_mode,
                         interpolate_nan=interpolate_nan,
                         nan_using_ppca_manifold=nan_using_ppca_manifold,
                         remove_tail_neurons=False,
                         remove_invalid_neurons=False)
        return trace_opt

    @property
    def df_of_current_traces(self):
        """
        Dataframe of the traces of all neurons with current options

        Note that the traces are remembered, so they should only be slow once; see also _calculate_other_traces
        """
        return self._calculate_current_traces(self.neurons_by_channel[self.get_trace_opt()['channel_mode']])

    def _calculate_current_traces(self, names) -> pd.DataFrame:
        trace_opt = self.get_trace_opt()
        calculated = self._calculated_traces[tuple(trace_opt.items())]
        missing = [name for name in names if name not in calculated]
        if missing:
            if trace_opt['residual_mode'] != 'none':
                # The modes to subtract are calculated from all neurons; otherwise the neurons are independent
                missing = self.neurons_by_channel[trace_opt['channel_mode']]
            calculated.update(self.dat.calc_default_traces(**trace_opt, neuron_names=tuple(missing), min_nonnan=None))
        return pd.DataFrame({name: calculated[name] for name in sorted(names)})

    def _calculate_other_traces(self):
        """
        While the user does nothing: calculate the traces of all neurons, one by one so that the GUI still reacts

        They are only needed for the correlation layers, but would take several seconds then
        """
        trace_opt = self.get_trace_opt()
        # Removing PPCA outliers may need a slow fit (~20 s) for each call, if the result can not be saved
        if self.changeTraceTrackletDropdown.currentText() != 'traces' or trace_opt['nan_using_ppca_manifold']:
            return
        calculated = self._calculated_traces[tuple(trace_opt.items())]
        missing = [name for name in self.neurons_by_channel[trace_opt['channel_mode']] if name not in calculated]
        if missing:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')  # Napari would show them, but the user did not ask for this neuron
                    self._calculate_current_traces(missing[:1])
            except Exception as e:
                # The user gets this error when the trace is needed
                self.logger.debug(f"Could not calculate the trace of {missing[0]} in advance: {e}")
                return
            self._idle_timer.start(5)

    def update_stored_tracklets_for_plotting(self):
        name = self.current_neuron_name
        tracklets_dict, tracklet_current, current_name = self.dat.calculate_tracklets(name)
        self.logger.debug(f"Found {len(tracklets_dict)} tracklets for {name}")
        if tracklet_current is not None:
            self.logger.debug("Additionally found 1 currently selected tracklet")
        self.y_tracklets_dict = tracklets_dict
        self.current_tracklet = tracklet_current
        self.current_tracklet_name = current_name

    def get_track_data(self):
        self.current_neuron_name = self.changeNeuronDropdown.currentText()
        return self.build_tracks_from_name()

    def color_using_behavior(self):
        # The shading is the same for all neurons and options, so it stays until the axis is cleared or
        # update_behavior_shading removes it
        if self.static_ax.patches:
            return
        if self.dat.worm_posture_class.has_beh_annotation:
            additional_shaded_state = self.changeSubplotShading.currentText()
            # Convert to BehaviorCodes, if valid
            if additional_shaded_state == 'none':
                additional_shaded_states = []
            else:
                additional_shaded_states = [BehaviorCodes[additional_shaded_state.upper()]]
            self.dat.shade_axis_using_behavior(self.static_ax, additional_shaded_states=additional_shaded_states)

    def remove_behavior_shading(self):
        ax = self.static_ax
        # Remove axvspan elements while retaining lines
        for artist in ax.get_children():
            if isinstance(artist, plt.matplotlib.patches.Polygon):  # Check if it's an axvspan
                artist.remove()

    def update_behavior_shading(self):
        self.remove_behavior_shading()
        self.color_using_behavior()
        self.draw_subplot()

    # def save_annotations(self):
    #     self.update_dataframe_using_points()
    #     # self.df[self.current_name] = new_df[self.current_name]
    #
    #     out_fname = self.annotation_output_name
    #     self.df.to_hdf(out_fname, 'df_with_missing')
    #
    #     out_fname = str(Path(out_fname).with_suffix('.csv'))
    #     #     df_old = pd.read_csv(out_fname)
    #     #     df_old[name] = df_new[name]
    #     #     df_old.to_csv(out_fname, mode='a')
    #     self.df.to_csv(out_fname)  # Just overwrite
    #
    #     print(f"Saved manual annotations for neuron {self.current_name} at {out_fname}")

    def update_dataframe_using_final_tracks_layer(self):
        logging.warning("DEPRECATION WARNING: Overwriting tracks using manual points from final_tracks layer")
        # Note: this allows for manual changing of the points
        new_df = self.build_df_of_current_points()

        self.dat.final_tracks = self.dat.final_tracks.drop(columns=self.current_neuron_name, level=0)
        self.dat.final_tracks = pd.concat([self.dat.final_tracks, new_df], axis=1)

    def build_df_of_current_points(self) -> pd.DataFrame:
        name = self.current_neuron_name
        new_points = self.final_track_layer.data

        # Initialize as dict and immediately create dataframe
        coords = ['z', 'x', 'y', 'likelihood']
        coords2ind = {'z': 1, 'x': 2, 'y': 3, 'likelihood': None}
        tmp_dict = {}
        for c in coords:
            key = (name, c)
            pts_ind = coords2ind[c]
            if pts_ind is not None:
                tmp_dict[key] = new_points[:, pts_ind]
            else:
                tmp_dict[key] = np.ones(new_points.shape[0])

        df_new = pd.DataFrame(tmp_dict)

        # col = pd.MultiIndex.from_product([[self.current_name], ['z', 'x', 'y', 'likelihood']])
        # df_new = pd.DataFrame(columns=col, index=self.dat.final_tracks.index)
        #
        # df_new[(name, 'z')] = new_points[:, 1]
        # df_new[(name, 'x')] = new_points[:, 2]
        # df_new[(name, 'y')] = new_points[:, 3]
        # df_new[(name, 'likelihood')] = np.ones(new_points.shape[0])

        return df_new

    def build_tracks_from_name(self):
        neuron_name = self.current_neuron_name
        traces = available_trace_table(self.dat, self.current_trace_channel)
        if (neuron_name not in self.dat.final_tracks or
                (self.changeTraceTrackletDropdown.currentText() == 'traces'
                 and not trace_tables_share_neuron_ids(traces, self.dat.final_tracks))):
            # A fluorescence ROI can have a trace without a corresponding track.
            return np.empty((0, 4)), np.empty((0, 5))
        df_single_track = self.dat.final_tracks[neuron_name]
        likelihood_threshold = self.dat.likelihood_thresh
        units = self.dat.physical_unit_conversion
        z_to_xy_ratio = units.z_to_xy_ratio if units is not None else 1.0
        all_tracks_array, track_of_point, to_remove = build_tracks_from_dataframe(df_single_track,
                                                                                  likelihood_threshold,
                                                                                  z_to_xy_ratio)

        self.bad_points = to_remove
        return all_tracks_array, track_of_point

    def _add_correlation_heatmap_layer(self, y, layer_name):
        """Shared helper: color neurons by correlation to a given timeseries y."""
        df = self.df_of_current_traces
        traces = available_trace_table(self.dat, self.current_trace_channel)
        if not trace_tables_share_neuron_ids(traces, available_trace_table(self.dat)):
            self.logger.warning("No corresponding segmentation labels for this ROI table")
            return
        val_to_plot = correlate_columns(df, y)
        # Square but keep the sign; de-emphasizes very small correlations
        val_to_plot = val_to_plot * np.abs(val_to_plot)
        which_layers = [('heatmap', 'custom_val_to_plot', layer_name)]
        heatmap_kwargs = dict(val_to_plot=val_to_plot, t=self.t, scale_to_minus_1_and_1=True)
        self.logger.debug(f'Calculated correlation values: {val_to_plot}')
        self.dat.add_layers_to_viewer(self.viewer, which_layers=which_layers, heatmap_kwargs=heatmap_kwargs,
                                      layer_opt=dict(opacity=1.0))
        # Move the IDs to the top, so they are not obscured
        for name in ('Suggested IDs', 'Manual IDs'):
            if name in self.viewer.layers:
                self.viewer.layers.move(self.viewer.layers.index(self.viewer.layers[name]), -1)

    def add_layer_colored_by_correlation_to_current_neuron(self):
        """
        Get the correlation between the current neuron and the rest...
        for now the dataframe needs to be recalculated
        """
        y = self.y_trace_mode
        layer_name = f'correlation_to_{self.current_neuron_name}_at_t_{self.t}'
        self._add_correlation_heatmap_layer(y, layer_name)

    def add_layer_colored_by_correlation_to_reference_trace(self):
        """Color neurons by correlation to the selected reference trace (including custom timeseries)."""
        ref_trace_name = self.changeReferenceTrace.currentText()
        if ref_trace_name == "None":
            self.logger.warning("No reference trace selected")
            return

        try:
            t, y = self.calculate_trace(trace_name=ref_trace_name)
        except Exception as e:
            self.logger.error("Failed to calculate reference trace '%s': %s", ref_trace_name, e)
            return

        if len(y) != len(self.df_of_current_traces):
            self.logger.error("Length mismatch: reference trace (%d) vs neuron traces (%d)",
                              len(y), len(self.df_of_current_traces))
            return

        layer_name = f'correlation_to_ref_{ref_trace_name}_at_t_{self.t}'
        self._add_correlation_heatmap_layer(y, layer_name)


def show_project_sanity_problems(problems: List[str], parent=None, fatal: bool = False,
                                 title: str = "Project data problem detected"):
    """Show user-facing project sanity problems in a modal dialog (and log them)."""
    if not problems:
        return
    text = "\n\n".join(problems)
    logging.error("Project sanity check found problems:\n%s", text)
    try:
        msg_box = QtWidgets.QMessageBox(parent)
        msg_box.setWindowTitle(title)
        msg_box.setIcon(QtWidgets.QMessageBox.Critical if fatal else QtWidgets.QMessageBox.Warning)
        msg_box.setText("The project data looks invalid; traces may be missing or unreliable.")
        msg_box.setDetailedText(text)
        msg_box.setInformativeText(problems[0])
        msg_box.setStandardButtons(QtWidgets.QMessageBox.Ok)
        msg_box.exec_()
    except Exception as e:
        # Never let dialog display failure mask the underlying data problem
        logging.error("Failed to show problem dialog: %s", e)


def fit_viewer_window_to_screen(viewer: napari.Viewer, min_width: int = 0, min_height: int = 0):
    """
    Resize/reposition the napari window so it fits on the current screen.

    On smaller displays (e.g. standard 14" laptops) the default window geometry can
    place the bottom trace plot dock off-screen, so traces appear "missing" until the
    window is dragged up.

    If the window is smaller than min_width or min_height, it is made larger, as far as the screen allows.
    """
    try:
        qt_window = viewer.window._qt_window
        if qt_window.isMaximized() or qt_window.isFullScreen():
            return
        screen = qt_window.screen().availableGeometry()
        # The title bar and borders also need space, but are not part of the window size
        frame = qt_window.frameGeometry().size() - qt_window.size()
        max_width, max_height = screen.width() - frame.width(), screen.height() - frame.height()
        new_width = min(max(qt_window.width(), min_width), max_width)
        new_height = min(max(qt_window.height(), min_height), max_height)
        qt_window.resize(new_width, new_height)
        # Clamp position so the whole window is on-screen
        x = min(max(qt_window.x(), screen.x()), screen.x() + max_width - new_width)
        y = min(max(qt_window.y(), screen.y()), screen.y() + max_height - new_height)
        qt_window.move(x, y)
    except Exception as e:
        logging.warning("Could not fit napari window to screen: %s", e)


def set_initial_sizes(viewer: napari.Viewer, plot_dock: QtWidgets.QDockWidget,
                      panel_dock: QtWidgets.QDockWidget = None):
    """
    Give the napari window and our panels a useful size when the GUI opens, so that nobody has to drag them larger

    The default window of napari is too small for our panels: the plot was only 50 pixels high. If the panels fit into
    the window (napari remembers the last size), its size is not changed.
    """
    def set_sizes():
        qt_window = viewer.window._qt_window
        if qt_window.width() < 1200 or qt_window.height() < 800:
            fit_viewer_window_to_screen(viewer, min_width=1500, min_height=1000)
        else:
            fit_viewer_window_to_screen(viewer)
        _set_initial_panel_sizes(viewer, plot_dock, panel_dock)

    try:
        set_sizes()
        # Again after the window has its final size: maximizing and the title bar take a moment after the program is
        # running. The timers are deleted with the window, i.e. they never run after closing it
        when_running, after_a_moment = QTimer(viewer.window._qt_window), QTimer(viewer.window._qt_window)
        for timer in (when_running, after_a_moment):
            timer.setSingleShot(True)
        when_running.timeout.connect(lambda: after_a_moment.start(200))
        after_a_moment.timeout.connect(set_sizes)
        when_running.start(0)
    except Exception as e:  # The GUI should open anyway
        logging.warning("Could not set the initial size of the window and panels: %s", e)


def _set_initial_panel_sizes(viewer, plot_dock, panel_dock):
    try:
        qt_window = viewer.window._qt_window
        height = qt_window.height()
        plot_height = int(min(max(plot_dock.sizeHint().height(), 0.3 * height), 0.45 * height))
        # On small screens, the layer lists on the left need the full height, so the plot starts to the right of them
        layer_docks = [viewer.window._qt_viewer.dockLayerControls, viewer.window._qt_viewer.dockLayerList]
        height_of_layers = sum(dock.minimumSizeHint().height() for dock in layer_docks if dock.isVisible())
        height_of_bars = qt_window.menuBar().height() + qt_window.statusBar().height()
        has_space_below_layers = height_of_layers + plot_height + height_of_bars <= height
        qt_window.setCorner(Qt.BottomLeftCorner,
                            Qt.BottomDockWidgetArea if has_space_below_layers else Qt.LeftDockWidgetArea)
        qt_window.resizeDocks([plot_dock], [plot_height], Qt.Vertical)
        if panel_dock is not None:
            qt_window.resizeDocks([panel_dock], [panel_dock.sizeHint().width()], Qt.Horizontal)
    except Exception as e:
        logging.warning("Could not set the initial size of the panels: %s", e)


def napari_trace_explorer_from_config(project_path: str, app=None,
                                      load_tracklets=True, force_tracklets_to_be_sparse=True,
                                      DEBUG=False, **kwargs):
    # A parent QT application must be initialized first
    os.environ["NAPARI_ASYNC"] = "1"
    # os.environ["NAPARI_PERFMON"] = "1"
    # os.environ["NAPARI_OCTREE"] = "1" # No effect in tests; seems to only matter in 2d
    start_time = time.time()
    if app is None:
        started_new_app = True
        app = QApplication([])
    else:
        started_new_app = False

    # Build project class that has all the data
    initialization_kwargs = dict(use_custom_padded_dataframe=False,
                                 force_tracklets_to_be_sparse=force_tracklets_to_be_sparse,
                                 set_up_tracklet_interactivity=load_tracklets)
    project_data = ProjectData.load_final_project_data(project_path,
                                                       to_load_tracklets=load_tracklets,
                                                       to_load_interactivity=load_tracklets,
                                                       to_load_segmentation_metadata=True,
                                                       initialization_kwargs=initialization_kwargs, allow_hybrid_loading=True)
    if DEBUG:
        logging.debug(project_data)
    # If I don't set this to false, need to debug custom dataframe here
    project_data.use_custom_padded_dataframe = False
    # project_data.load_interactive_properties()
    ui, viewer = napari_trace_explorer(project_data, app=app, load_tracklets=load_tracklets, start_time=start_time,
                                       **kwargs)

    # Python's garbage collector would otherwise check all of the loaded data regularly, which stops the gui for 1-2 s
    gc.freeze()

    # Note: don't use this in jupyter
    napari.run()
    logging.info("Successfully quit napari application")
    sys.exit()


def napari_trace_explorer(project_data: ProjectData,
                          app: QApplication = None,
                          viewer: napari.Viewer = None,
                          to_print_fps: bool = False, start_time=None, **kwargs):
    """Current function for building the explorer (1/11/2022)"""
    logging.debug("Starting GUI setup")
    # Make sure ctrl-c works
    # https://python.tutorialink.com/what-is-the-correct-way-to-make-my-pyqt-application-quit-when-killed-from-the-console-ctrl-c/
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    # Build Napari and add data layers
    ui = NapariTraceExplorer(project_data, app, **kwargs)

    # Surface clear errors for common failure modes (empty traces, failed segmentation).
    # Missing traces is fatal (nothing to show); suspicious segmentation still lets the
    # GUI open so the user can inspect it, but they get an explicit warning first.
    problems = check_traces_and_segmentation_sanity(project_data)
    if problems:
        traces_missing = any(p.startswith("No traces found") for p in problems)
        show_project_sanity_problems(problems, fatal=traces_missing)
        if traces_missing:
            raise NoNeuronsError("cannot open trace explorer: no traces found")

    if viewer is None:
        ui.logger.info("Creating a new Napari window")
        viewer = napari.Viewer(ndisplay=3)
    ui.dat.add_layers_to_viewer(viewer, dask_for_segmentation=False)

    if project_data.neuropal_manager.has_complete_neuropal:
        ui.dat.add_layers_to_viewer(viewer, which_layers=['Neuropal', 'Neuropal segmentation', 'Neuropal Ids'])

    # Actually dock my additional gui elements
    ui.setup_ui(viewer)
    panel_dock = viewer.window.add_dock_widget(ui)
    ui.show()
    change_viewer_time_point(viewer, t_target=10)

    set_initial_sizes(viewer, plot_dock=ui.plot_dock, panel_dock=panel_dock)
    # Napari would remember the size when closing, but the trace explorer replaces that function (see on_close)
    QApplication.instance().aboutToQuit.connect(viewer.window._qt_window._save_current_window_settings)

    if to_print_fps:
        add_fps_printer(viewer)

    ui.logger.info("Finished GUI setup. If nothing is showing, trying quitting and running again")
    ui.logger.info("If the window or docks look cut off, drag the napari window up/resize it; "
                   "the trace plot is in a dock at the bottom of the window")
    if start_time is not None:
        ui.logger.info(f"Time to initialize: {time.time() - start_time:.2f} s")
    return ui, viewer


def napari_behavior_explorer_from_config(project_path, fluorescence_fps=True, DEBUG=False):
    # Load project
    project_data = ProjectData.load_final_project_data_from_config(project_path)

    # Load specific data
    try:
        df_kymo = project_data.worm_posture_class.curvature(fluorescence_fps=fluorescence_fps)
    except NoBehaviorAnnotationsError as e:
        print("No behavior annotations were found; showing only the video")
        df_kymo = None
        
    video_fname = project_data.worm_posture_class.behavior_video_btf_fname(raw=True)
    try:
        # store = tifffile.imread(video_fname, aszarr=True)
        # video_zarr = zarr.open(store, mode='r')
        video_zarr = project_data.worm_posture_class.raw_behavior_video
    except ValueError:
        print("Failed to open video as tiff; trying zarr format")
        print(video_fname)
        return
    if video_zarr is None:
        print("No behavior video found (raw data or project copy); see the log for the searched locations")
        return
    # Subset video to be the same fps as the fluorescence
    if fluorescence_fps:
        video_zarr = video_zarr[::project_data.physical_unit_conversion.frames_per_volume, :, :]
    video = video_zarr

    # dask_chunk = list(video_zarr.chunks).copy()
    # dask_chunk[0] = 1000
    # video = dask.array.from_zarr(video_zarr, chunks=dask_chunk)

    # Main viewer
    viewer = napari.view_image(video)

    # Kymograph subplot
    if fluorescence_fps:
        aspect = 1
    else:
        aspect = 24
    mpl_widget = PlotQWidget()
    static_ax = mpl_widget.canvas.fig.subplots()
    # Get vmin and vmax dynamically
    if df_kymo is not None:
        vmin = np.nanquantile(df_kymo.values, 0.01)
        vmax = np.nanquantile(df_kymo.values, 0.99)
        static_ax.imshow(df_kymo.T, aspect=aspect, vmin=vmin, vmax=vmax, cmap='RdBu')
    plot_dock = viewer.window.add_dock_widget(mpl_widget, area='bottom')
    set_initial_sizes(viewer, plot_dock=plot_dock)

    # Callback: click on the kymograph to change the viewer time
    def on_subplot_click(event):
        t = event.xdata
        change_viewer_time_point(viewer, t_target=t)
    mpl_widget.canvas.mpl_connect('button_press_event', on_subplot_click)

    # Callback: when the time is changed, update a vertical line on the kymograph
    def get_time_line_options():
        return dict(x=viewer.dims.current_step[0], color='black')

    time_line = static_ax.axvline(**get_time_line_options())

    @viewer.dims.events.current_step.connect
    def update_time_line(event):
        time_options = get_time_line_options()
        time_line.set_xdata(time_options['x'])
        time_line.set_color(time_options['color'])
        mpl_widget.draw()

    # Start gui loop
    napari.run()
