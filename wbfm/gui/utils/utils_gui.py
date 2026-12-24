import logging
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple, Union

import napari
import numpy as np
import pandas as pd
from PyQt5.QtCore import QTimer
from PyQt5 import QtGui
from PyQt5.QtCore import pyqtSignal, Qt, QItemSelectionModel, QSignalBlocker
from PyQt5.QtWidgets import QComboBox, QVBoxLayout, QMessageBox, QStyledItemDelegate
from PyQt5.QtWidgets import QApplication, QWidget, QGridLayout, QTableView, QAbstractItemView, QListWidget, QLabel, QPushButton
from PyQt5.QtCore import QEvent, QSize
from PyQt5.QtWidgets import QAbstractButton, QScrollArea, QFrame, QSlider, QAbstractSpinBox
from PyQt5.QtGui import QStandardItemModel, QStandardItem

from wbfm.utils.general.utils_hardcoded import SUGGESTED_ID_WITHOUT_ACTIVITY


def _fix_dimension_for_plt(crop_sz, dat_crop):
    # Final output should be XYC
    if len(dat_crop.shape) == 3:
        if crop_sz is None:
            # Just visualize center of worm
            dat_crop = dat_crop[15]  # Remove z
        else:
            dat_crop = dat_crop[0]
    return np.array(dat_crop)


def array2qt(img):
    # From: https://stackoverflow.com/questions/34232632/convert-python-opencv-image-numpy-array-to-pyqt-qpixmap-image
    h, w, channel = img.shape
    # bytesPerLine = 3 * w
    # return QtGui.QPixmap(img.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    new_img = QtGui.QImage(img.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
    return QtGui.QPixmap.fromImage(new_img)


def zoom_using_layer_in_viewer(viewer: napari.Viewer, layer_name='pts_with_future_and_past', zoom=None,
                               layer_is_full_size_and_single_neuron=True, ind_within_layer=None) -> None:
    # Get current point
    t = viewer.dims.current_step[0]
    if layer_name in viewer.layers:
        layer = viewer.layers[layer_name]

        if layer_is_full_size_and_single_neuron:
            tzxy = get_zxy_from_single_neuron_layer(layer, t)
        else:
            tzxy = get_zxy_from_multi_neuron_layer(layer, t, ind_within_layer)
        print(f"Centering screen using: tzxy={tzxy} from layer {layer}")
    else:
        print(f"Layer {layer_name} not found; no zooming")
        return

    # Enhancement: better way to check for nesting
    if len(tzxy) == 1:
        tzxy = tzxy[0]
    if len(tzxy) == 1:
        tzxy = tzxy[0]
    # Data may be actually a null value (but t should be good)
    tzxy[0] = t
    zoom_using_viewer(tzxy, viewer, zoom)


def zoom_using_viewer(tzxy, viewer, zoom):
    try:
        is_positive = tzxy[2] > 0 and tzxy[3] > 0
        is_finite = not all(np.isnan(tzxy))
        # Center to the neuron in xy
        if zoom is not None:
            viewer.camera.zoom = zoom
        if is_positive and is_finite:
            viewer.camera.center = tzxy[1:]
        # Center around the neuron in z
        if is_positive and is_finite:
            # Not the same as the position: napari starts half a plane before the first one
            z_start, _, z_step = viewer.dims.range[1]
            step = (tzxy[0], round((tzxy[1] - z_start) / z_step), 0, 0)
            if viewer.dims.ndisplay == 3 and tzxy[0] == viewer.dims.current_step[0]:
                # All planes are visible in 3D, so only stop napari from loading the same volume again
                with viewer.dims.events.current_step.blocker(viewer._update_layers):
                    viewer.dims.current_step = step
            else:
                viewer.dims.current_step = step
    except IndexError:
        logging.warning("Index error in zooming; skipping")
        return


def get_zxy_from_single_neuron_layer(layer, t, ind_within_layer=None):
    return layer.data[t]


def get_zxy_from_multi_neuron_layer(layer, t, ind_within_layer=None):
    # e.g. text labels, with all neurons in a time point in a row (thus t is no longer a direct index)
    # Or, if nans have been dropped from an otherwise full-size layer
    # Note: if ind_within_layer is None, it has no effect
    dat = layer.data
    if dat.shape[1] == 5:
        # Tracks layer; neuron index is now first column
        dat = dat[:, 1:]
    elif dat.shape[1] == 4:
        # Points layer
        pass
    else:
        raise ValueError(f"Unrecognized layer shape {dat.shape}")
    ind = dat[:, 0] == t

    if len(np.where(ind)[0]) == 0:
        fake_dat = np.zeros_like(dat[0, :])
        fake_dat[0] = t
        # logging.warning(f"Time {t} not found in layer: {layer.data[:, 0]}")
        return fake_dat
    else:
        if ind_within_layer is not None:
            return dat[ind, :][ind_within_layer, :]
        else:
            return dat[ind, :]


def change_viewer_time_point(viewer: napari.Viewer,
                             dt: int = None, t_target: int = None, a_max: int = None) -> tuple:
    # Increment time
    if dt is not None:
        t = np.clip(viewer.dims.current_step[0] + dt, a_min=0, a_max=a_max)
    elif t_target is not None:
        t = np.clip(t_target, a_min=0, a_max=a_max)
    else:
        raise ValueError("Must pass either target time or dt")
    tzxy = (t,) + viewer.dims.current_step[1:]
    viewer.dims.current_step = tzxy

    return tzxy


def add_fps_printer(viewer):
    # From: https://github.com/napari/napari/issues/836
    def fps_status(viewer, x):
        # viewer.help = f'{x:.1f} frames per second'
        print(f'{x:.1f} frames per second')

    viewer.window.qt_viewer.canvas.measure_fps(callback=lambda x: fps_status(viewer, x))


def build_gui_for_grid_plots(parent_folder, DEBUG=False):
    # Build a GUI for selecting which grid plots to view
    # Each grid plot is a png file
    # Subfolder structure is:
    # parent_folder
    #  - folder of projects
    #    - folder of single project
    #      - folder called "4-traces"
    #        - individual png files
    # There can be many png files, and we want a dropdown to select which one to view

    # Get all the project parent folders
    project_parent_folders = [os.path.join(parent_folder, x) for x in os.listdir(parent_folder) if os.path.isdir(os.path.join(parent_folder, x))]
    # Get individual project_folders as a nested dictionary of {project_parent_folder: {project_name: project_folder}}
    project_folders = {}
    for project_parent_folder in project_parent_folders:
        # Set the outer key as just the folder name
        key = os.path.basename(project_parent_folder)
        project_folders[key] = {os.path.basename(x): os.path.join(project_parent_folder, x)
                                    for x in os.listdir(project_parent_folder)
                                    if os.path.isdir(os.path.join(project_parent_folder, x))}

    # Remove any folders that have not subfolders
    project_folders = {k: v for k, v in project_folders.items() if len(v) > 0}

    # Get all the png files as a nested dictionary of {project_parent_folder: {project_name: {png_basename: png_full_path}}}
    png_files = {}
    for project_parent_folder, project_name_dict in project_folders.items():
        png_files[project_parent_folder] = {}
        for project_name, project_full_path in project_name_dict.items():
            this_subfolder = os.path.join(project_full_path, "4-traces")
            # There could be other folders with different subfolders, so skip if this isn't a folder
            if not os.path.isdir(this_subfolder):
                continue
            png_basename = [x for x in os.listdir(this_subfolder) if x.endswith(".png")]
            png_full_path = [os.path.join(this_subfolder, x) for x in png_basename]
            # Do not save if there are no png files
            if len(png_basename) > 0:
                png_files[project_parent_folder][project_name] = dict(zip(png_basename, png_full_path))

    # Remove any folders that have no subfolders
    png_files = {k: v for k, v in png_files.items() if len(v) > 0}
    # Remove subfolders that have no png files
    for k, v in png_files.items():
        png_files[k] = {k2: v2 for k2, v2 in v.items() if len(v2) > 0}

    # Build the GUI using qtwidgets
    app = QApplication([])
    window = QWidget()
    layout = QVBoxLayout()
    window.setLayout(layout)
    # Add a dropdown to select the folder of projects
    project_parent_dropdown = QComboBox()
    project_parent_dropdown.addItems(png_files.keys())
    layout.addWidget(project_parent_dropdown)

    # Add a dropdown to select the project within the folder
    project_dropdown = QComboBox()
    layout.addWidget(project_dropdown)

    # Add a dropdown to select the png file
    png_dropdown = QComboBox()
    layout.addWidget(png_dropdown)
    # Add a button to view the selected png file
    view_button = QPushButton("View")
    layout.addWidget(view_button)
    # Add a popup if the image isn't found
    popup = QMessageBox()
    popup.setWindowTitle("Error")
    popup.setText("Image not found")
    popup.setIcon(QMessageBox.Critical)
    popup.setStandardButtons(QMessageBox.Ok)

    # Callback to update the png dropdown when the project dropdown is changed
    def update_png_dropdown():
        project_name = project_dropdown.currentText()
        project_parent_name = project_parent_dropdown.currentText()
        # Do not try if no project is selected
        if project_name == "" or project_parent_name == "":
            return
        # print("Updating png dropdown for: ", project_parent_name, project_name)
        keys = list(png_files[project_parent_name][project_name].keys())
        png_dropdown.clear()
        png_dropdown.addItems(keys)
        # Set the default value as an item that contains the word 'beh'
        for i, key in enumerate(keys):
            if "beh" in key.lower():
                png_dropdown.setCurrentIndex(i)
                break

    # Callback to view the selected png file
    def view_png():
        project_parent_name = project_parent_dropdown.currentText()
        project_name = project_dropdown.currentText()
        png_name = png_dropdown.currentText()
        # Do not try if no file is selected
        if png_name == "" or project_name == "" or project_parent_name == "":
            return
        png_path = png_files[project_parent_name][project_name][png_name]
        # Display the image if it exists using the system default image viewer
        if os.path.exists(png_path):
            print("Opening: ", png_path)
            path = os.path.realpath(png_path)
            if sys.platform == "win32":
                os.startfile(path)
            else:
                opener = "open" if sys.platform == "darwin" else "xdg-open"
                subprocess.call([opener, path])
        else:
            popup.exec()

    # Callback to update the project dropdown when the project parent dropdown is changed
    def update_project_dropdown():
        project_parent_folder = project_parent_dropdown.currentText()
        keys = list(png_files[project_parent_folder].keys())
        project_dropdown.clear()  # Note that this triggers the update_png_dropdown callback
        project_dropdown.addItems(keys)
        project_dropdown.setCurrentIndex(0)
        # print("Updating project dropdown for: ", project_parent_folder)
        # print(png_files[project_parent_folder])

    # Connect the callbacks, ensuring that the parent folder is updated first
    project_parent_dropdown.currentTextChanged.connect(update_project_dropdown)
    project_dropdown.currentTextChanged.connect(update_png_dropdown)
    view_button.clicked.connect(view_png)

    # Set the parent dropdown folder, in order to trigger the callbacks
    project_parent_dropdown.setCurrentIndex(1)
    project_parent_dropdown.setCurrentIndex(0)

    window.show()
    app.exec()


def on_close(self, event, widget, callbacks):
    # Copied from deeplabcut-napari
    # https://github.com/DeepLabCut/napari-deeplabcut/blob/c05d4a8eb58716da96b97d362519d4ee14e21cac/src/napari_deeplabcut/_widgets.py#L121
    choice = QMessageBox.warning(
        widget,
        "Warning",
        "Automatically saving data... Are you certain you want to quit? \n"
        "Regardless, please do NOT kill the terminal until you see the message: 'Saving successful!'",
        QMessageBox.Yes | QMessageBox.No,
    )
    # To be used for auto-saving. If something can't be saved, the callback asks if the user wants to quit anyway
    is_closing = choice == QMessageBox.Yes
    can_close = all([callback(is_closing=is_closing) for callback in callbacks])

    if is_closing and can_close:
        event.accept()
        # Call the main quit function
        widget.main_window.quit()
    else:
        event.ignore()


def overwrite_safely(fname: Union[str, Path], write: Callable[[Path], None]):
    """
    If the new file can't be written completely, e.g. because the disk is full, the old file is not changed

    Does not replace the file itself, because its owner and permissions are important in shared folders

    Parameters
    ----------
    fname
    write: function that writes the file with the given name
    """
    fname = Path(fname)
    if not os.access(fname.parent, os.W_OK):  # But maybe the file itself can be changed
        write(fname)
        return
    temporary = fname.with_name(f'{fname.stem}_temporary{fname.suffix}')
    try:
        write(temporary)
        shutil.copyfile(temporary, fname)
    finally:
        temporary.unlink(missing_ok=True)


def name_without_uncertain_mark(name: str) -> str:
    """AVAL_ -> AVAL. In our annotations, _ or ? at the end mean that the ID is uncertain"""
    return str(name).strip().rstrip("_?' ")


def swap_left_right(name: str) -> str:
    """
    AVAL -> AVAR; also if the name is uncertain (AVAL_), if there are several (RMDVL_AVAL), or for AVA_L

    Does not change neurons without a partner (AVL, RIR)
    """
    def swap(match):
        part = match.group()
        has_side = len(part) > 3 or re.fullmatch('(I1|I2|M2|M3|MC|D|V|)[LR]', part)
        if part[-1] not in 'LR' or not has_side:
            return part
        return part[:-1] + {'L': 'R', 'R': 'L'}[part[-1]]
    return re.sub('[A-Za-z0-9]+', swap, name)


class NonEditableDelegate(QStyledItemDelegate):
    def createEditor(self, parent, option, index):
        return None  # Disable editing


class ScrollablePanel(QScrollArea):
    """Shows the content with scroll bars, if it does not fit in the window"""
    _changed_by_mouse_wheel = (QComboBox, QSlider, QAbstractSpinBox)

    def __init__(self, content: QWidget, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setFocusPolicy(Qt.NoFocus)  # Otherwise it uses the arrow keys, which should change the time in napari
        self.setWidget(content)

    def sizeHint(self):
        # A normal scroll area would start narrower than the content. A few pixels more for the borders in napari
        return self.widget().sizeHint() + QSize(self.verticalScrollBar().sizeHint().width() + 6, 0)

    def set_up_wheel_and_keys(self):
        """
        Call this after adding all widgets. Changes three things:
        - The mouse wheel scrolls the panel, and not e.g. the dropdown with the neurons, if the mouse is over it
        - The keys always work in napari. Otherwise a dropdown gets them after it was used, e.g. "n" for the next entry
        - A dropdown with a long entry does not make the panel wider. The opened list still shows it completely
        """
        for widget in self.widget().findChildren(self._changed_by_mouse_wheel):
            widget.installEventFilter(self)
        for widget in self.widget().findChildren((QComboBox, QSlider, QAbstractButton)):
            widget.setFocusPolicy(Qt.NoFocus)
        for dropdown in self.widget().findChildren(QComboBox):
            dropdown.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            dropdown.setMinimumContentsLength(25)

    def eventFilter(self, watched, event):
        # Qt also uses this function for other widgets, e.g. the scroll bars
        bar = self.verticalScrollBar()
        if event.type() == QEvent.Wheel and isinstance(watched, self._changed_by_mouse_wheel) and bar.maximum() > 0:
            # Do not send the event to the scroll bar: Qt would send it back here, in an endless loop
            steps = event.angleDelta().y() / 120 * QApplication.wheelScrollLines()
            bar.setValue(bar.value() - round(steps * bar.singleStep()))
            return True
        return super().eventFilter(watched, event)


class NeuronNameEditor(QWidget):
    """
    Opens a table GUI for editing neuron names

    Has additional information on the right side, including:
    - A list of all neurons with the same Manual Annotation (duplicates)
    - A list of which neurons are "targeted" for manual annotation, which updates as neurons are named
    - A list of neurons that have been manually annotated, but are not on the "targeted" list

    If there are suggested IDs, they are shown next to the manual IDs. They are read-only and never saved: only the
    table has these columns, not the dataframe (self.df)

    The user saves the table, or closes the GUI. Until then, there is a copy of the changed table next to the file, in case
    the GUI crashes: see offer_to_restore_unsaved_changes

    """

    # Column of the suggestions -> title in the table
    suggestion_columns = {'ID1': 'Suggested ID', 'Confidence': 'Confidence', 'Most likely': 'Most likely IDs'}

    annotation_updated = pyqtSignal(str, str, str)
    multiple_annotations_updated = pyqtSignal(list, list, list)

    def __init__(self, neurons_to_id=None, df_suggestions=None, DEBUG=False):
        super().__init__()

        # Save options
        self.neurons_to_id = neurons_to_id
        # Shown in the table: neuron -> one string per suggestion column
        self.suggestions = None
        if df_suggestions is not None:
            if SUGGESTED_ID_WITHOUT_ACTIVITY in df_suggestions:
                # Important for the user: these IDs should not be used to analyze the activity
                self.suggestion_columns = {**self.suggestion_columns, 'ID1': 'Suggested ID (uses activity)'}
            shown = df_suggestions[list(self.suggestion_columns)].fillna('').astype(str)
            self.suggestions = dict(zip(df_suggestions['Neuron ID'].astype(str), shown.values.tolist()))

        # Set up the GUI
        layout = QGridLayout()

        self.tableView = QTableView()
        self.model = QStandardItemModel(self)
        self.tableView.setModel(self.model)

        # Make sure that selecting programmatically overwrites the previous selection
        self.tableView.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tableView.setSelectionBehavior(QAbstractItemView.SelectItems)

        # Set the initial size of the widget window. The width is also changed in _set_initial_width
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(int(screen.width() * 0.4), screen.height() - 40)  # Space for the title bar

        # The titles (top) and buttons (bottom) should be small
        layout.setRowStretch(1, 1)

        # The first column should be the largest
        layout.setColumnStretch(0, 7)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(2, 1)
        layout.setColumnStretch(3, 1)

        # Set up widgets
        self.duplicatesList = QListWidget()
        self.notIdedList = QListWidget()
        self.customIdedList = QListWidget()

        # Set up buttons
        self.swapLRButton = QPushButton("Swap L/R")
        self.swapLRButton.clicked.connect(self.swap_left_right_annotations)

        self.deleteAllButton = QPushButton("Delete All Annotations")
        self.deleteAllButton.clicked.connect(self.delete_all_annotations)

        # Set up each column in proper location
        layout.addWidget(QLabel("Editable table of neuron names"), 0, 0)
        layout.addWidget(self.tableView, 1, 0, 2, 1)
        layout.addWidget(QLabel("Duplicated IDs\n(please fix!)"), 0, 1)
        layout.addWidget(self.duplicatesList, 1, 1, 2, 1)
        layout.addWidget(QLabel("Neurons to ID"), 0, 2)
        layout.addWidget(self.notIdedList, 1, 2, 2, 1)
        layout.addWidget(QLabel("Custom\n(non-list) IDs"), 0, 3)
        layout.addWidget(self.customIdedList, 1, 3, 2, 1)

        layout.addWidget(self.swapLRButton, 3, 0)
        layout.addWidget(self.deleteAllButton, 3, 1)

        self.setLayout(layout)

        self.df = None
        self.df_datatypes = None
        self.filename = None

        # Set up signal

        # When data is changed, update the duplicates list and the stored dataframe
        self.model.dataChanged.connect(self.update_dataframe_range_from_table)
        self.model.dataChanged.connect(self.update_all_widgets)

        # Shortly after the first change, so that there is one copy if several cells change together
        self._saved_at = None  # When the table was saved before this session
        self._time_of_own_copy = None  # If this session wrote the unsaved copy
        self.has_unsaved_changes = False
        self._unsaved_copy_timer = QTimer(self)
        self._unsaved_copy_timer.setSingleShot(True)
        self._unsaved_copy_timer.setInterval(2000)
        self._unsaved_copy_timer.timeout.connect(self.write_unsaved_copy)
        self.model.dataChanged.connect(self._remember_unsaved_changes)
        self.multiple_annotations_updated.connect(self._remember_unsaved_changes)

        # Set custom delegate to prevent editing of first column
        non_editable_delegate = NonEditableDelegate()
        self.tableView.setItemDelegateForColumn(0, non_editable_delegate)

        if DEBUG:
            self.set_up_dummy_data()
        else:
            # Remove the close button, if part of a larger gui (default)
            self.setWindowFlag(Qt.WindowCloseButtonHint, False)

    def set_up_dummy_data(self):
        # Dummy data
        column_names = [self.original_id_column_name, self.manual_id_column_name, "Metadata"]
        data = [
            ["neuron_001", "VB02", "Metadata 1"],
            ["neuron_002", "VB02", "Metadata 2"],
            ["neuron_003", "AVAL", "Metadata 3"],
            ["neuron_004", "AVAL", "Metadata 4"],
            ["neuron_005", "AVAR", "Metadata 5"]
        ]
        self.df = pd.DataFrame(data, columns=column_names)
        self.df_datatypes = None
        # Actually set up
        self.import_dataframe(self.df, None)

    def get_set_of_neurons_to_id(self):
        """Initial creation should load from a yaml file"""
        neurons_to_id = self.neurons_to_id
        if neurons_to_id is None:
            return None
        else:
            return set(neurons_to_id)

    def _set_column_edit_flags(self):
        # Set all columns to be editable, except the first one (the original names)
        for row in range(self.model.rowCount()):
            for col in range(len(self.df.columns)):
                if col > 0:
                    self.model.item(row, col).setFlags(
                        self.model.item(row, col).flags() | Qt.ItemIsEditable
                    )
                else:
                    self.model.item(row, col).setFlags(
                        self.model.item(row, col).flags() | ~Qt.ItemIsEditable
                    )

    def mark_neuron_invalid(self, neuron_name: str) -> bool:
        """Mark the neuron's Notes in the editor, leaving persistence to the usual save action."""
        if self.df is None or self.notes_column_name not in self.df:
            return False
        id_column = self.df.columns.get_loc(self.original_id_column_name)
        matches = self.model.findItems(neuron_name, Qt.MatchExactly, id_column)
        if len(matches) != 1:
            return False

        item = self.model.item(matches[0].row(), self.notes_column_idx)
        notes = item.text()
        if 'invalid' not in notes.lower():
            # Replace standalone grid plot categories without changing free-form notes.
            fields = [field for field in notes.split(';') if field.strip().lower() not in ('', 'good', 'custom')]
            fields.append('Invalid')
            item.setText(';'.join(fields))  # dataChanged also updates the dataframe.
        return True

    def accept_suggested_id(self, neuron_name: str) -> Tuple[bool, str]:
        """
        Use the suggested ID as the manual ID, as if the user had typed it. Does not replace another manual ID

        Returns
        -------
        If the neuron has the suggested ID now, and a message for the user
        """
        suggested = (self.suggestions or {}).get(neuron_name, [''])[0]
        id_column = self.df.columns.get_loc(self.original_id_column_name)
        matches = self.model.findItems(neuron_name, Qt.MatchExactly, id_column)
        if suggested == '' or len(matches) != 1:
            return False, f"There is no suggested ID for {neuron_name}"
        item = self.model.item(matches[0].row(), self.manual_id_column_idx)
        current = item.text().strip()
        if current == suggested:
            return True, f"{neuron_name} already has the ID {suggested}"
        if current not in ('', neuron_name):  # Neurons without an ID may have their own name
            return False, f"{neuron_name} already has the ID {current}. To use {suggested}, delete {current} in the table"
        others = [n for n, name in self.original2custom().items() if name_without_uncertain_mark(name) == suggested]
        item.setText(suggested)  # dataChanged also updates the dataframe and the layer
        message = f"{neuron_name} has the ID {suggested} now"
        if others:
            message += f". Please check: {', '.join(others)} already had this ID"
        return True, message

    def jump_focus_to_neuron(self, neuron_name, column_name=None, column_offset=0):
        """
        Select based on the 'Neuron ID' column in the table

        Parameters
        ----------
        neuron_name
        column_name: str or None (default: None) - if None, use the manual_id_column_idx column
        column_offset: int (default: 0) - offset from the column index

        Returns
        -------

        """
        if column_name is None:
            column_idx = self.manual_id_column_idx
        else:
            column_idx = list(self.df.columns).index(column_name)
        if column_offset != 0:
            column_idx += column_offset
        row_index = self.df.index[self.df[self.original_id_column_name] == neuron_name].tolist()[0]
        # print(f"Selecting row: {row_index} with original name {neuron_name}")
        selection_model = self.tableView.selectionModel()
        cell_index = self.model.index(row_index, column_idx)
        # Use setCurrentIndex instead of select, to overwrite the previous selection
        selection_model.setCurrentIndex(cell_index, QItemSelectionModel.Select)
        # selection_model.select(cell_index, QItemSelectionModel.Select)

        # Jump to that cell in this window (not focus of main gui)
        self.setFocus()
        self.activateWindow()
        self.raise_()

        # Center the scroll bar on the first column of the selected cell
        first_col_cell_index = self.model.index(row_index, 0)
        self.tableView.scrollTo(first_col_cell_index, QAbstractItemView.PositionAtCenter)

        # Start editing the selected cell
        self.tableView.edit(cell_index)

    def update_table_from_dataframe(self):
        """
        Note that this doesn't emit the signal for updating manual annotations

        Returns
        -------

        """
        self.model.clear()
        titles = [] if self.suggestions is None else list(self.suggestion_columns.values())
        self.model.setHorizontalHeaderLabels(list(self.df.columns) + titles)
        for neuron, row in zip(self.df[self.original_id_column_name], self.df.values):
            row_items = [QStandardItem(str(item)) for item in row]
            if titles:
                for text in self.suggestions.get(str(neuron), [''] * len(titles)):
                    item = QStandardItem(text)
                    # Fully disabled, not only read-only: Tab should go from ID1 to ID2, as without suggestions
                    item.setFlags(Qt.NoItemFlags)
                    item.setForeground(Qt.darkGray)
                    row_items.append(item)
            self.model.appendRow(row_items)
        # They are the last columns, but are shown directly after the manual ID
        header = self.tableView.horizontalHeader()
        for i in range(len(titles)):
            header.moveSection(header.visualIndex(len(self.df.columns) + i), self.manual_id_column_idx + 1 + i)
        self._set_column_widths()
        if not self.isVisible():
            self._set_initial_width()  # Later, the user may have changed it

    def _set_column_widths(self):
        """As wide as the text, so that as many columns as possible are visible, but with space to type a name"""
        self.tableView.resizeColumnsToContents()
        for column in range(self.model.columnCount()):
            self.tableView.setColumnWidth(column, min(max(self.tableView.columnWidth(column), 75), 350))

    def _set_initial_width(self):
        """Make the window wide enough to show the suggested IDs without scrolling, or all columns if there are none"""
        header = self.tableView.horizontalHeader()
        last_column = self.model.columnCount() - 1  # The suggestions are added last, but shown after the manual ID
        width_of_columns = header.sectionPosition(last_column) + header.sectionSize(last_column)
        scroll_bar = self.tableView.verticalScrollBar().sizeHint().width()
        width_of_table = self.tableView.verticalHeader().sizeHint().width() + width_of_columns + scroll_bar + 4
        # The lists next to the table are 1/7 as wide as the table (setColumnStretch), but not narrower than their titles
        layout = self.layout()
        width = width_of_table + layout.contentsMargins().left() + layout.contentsMargins().right()
        for column in range(1, layout.columnCount()):
            items = [layout.itemAtPosition(row, column) for row in range(layout.rowCount())]
            title_width = max(item.minimumSize().width() for item in items if item is not None)
            width += layout.horizontalSpacing() + max(title_width, width_of_table // 7 + 1)
        max_width = int(QApplication.primaryScreen().availableGeometry().width() * 0.9)
        self.resize(min(max(self.width(), width), max_width), self.height())

    def update_dataframe_from_table(self):
        """
        Update the dataframe from the table

        Should preserve the original datatypes of the dataframe

        Returns
        -------

        """
        for row in range(self.model.rowCount()):
            for col in range(len(self.df.columns)):
                self.update_dataframe_cell_from_table(col, row)

    def update_dataframe_cell_from_table(self, col, row, emit_signal=True):
        string_data = self.model.item(row, col).text()
        # Also emit a signal if this is the "ID1" column
        # print(f"Updating dataframe cell: {row}, {col} to {string_data}")
        if emit_signal and col == self.manual_id_column_idx:
            original_name = str(self.df.at[row, self.original_id_column_name])
            old_name = str(self.df.at[row, self.manual_id_column_name])
            new_name = string_data
            if old_name != new_name:
                logging.info(f"Changing neuron name: {old_name} -> {new_name}")
                self.annotation_updated.emit(original_name, old_name, new_name)

        self._set_dataframe_cell(row, col, string_data)

    def _set_dataframe_cell(self, row, col, string_data):
        dtype = self.df_datatypes[col]
        if dtype == np.int64:
            self.df.iat[row, col] = int(string_data)
        elif dtype == np.float64:
            self.df.iat[row, col] = float(string_data)
        else:
            # Probably object
            self.df.iat[row, col] = string_data

    @property
    def manual_id_column_idx(self):
        return list(self.df.columns).index(self.manual_id_column_name)

    @property
    def manual_id_column_name(self):
        return "ID1"

    @property
    def original_id_column_name(self):
        return "Neuron ID"
    
    @property
    def notes_column_idx(self):
        return list(self.df.columns).index(self.notes_column_name)

    @property
    def notes_column_name(self):
        return "Notes"

    def update_dataframe_range_from_table(self, top_left, bottom_right):
        for row in range(top_left.row(), bottom_right.row() + 1):
            for column in range(top_left.column(), min(bottom_right.column() + 1, len(self.df.columns))):
                item = self.model.item(row, column)
                if item:
                    self.update_dataframe_cell_from_table(column, row)

    def import_dataframe(self, df, filename):
        # Set up data table
        self.df = df
        self.update_table_from_dataframe()
        self.df_datatypes = df.dtypes
        with QSignalBlocker(self.model):  # Otherwise the dataframe and all lists are updated after every cell
            self._set_column_edit_flags()
        self.update_dataframe_from_table()
        self.update_all_widgets()

        # Set up filename, which will be used to save the dataframe
        self.filename = filename
        # Setting up the table counts as a change
        self.has_unsaved_changes = False
        self._unsaved_copy_timer.stop()
        if filename is None:
            return
        # Before saving it again
        times = [f.stat().st_mtime for f in (Path(filename), Path(filename).with_suffix('.h5')) if f.exists()]
        self._saved_at = max(times, default=None)
        # Save initial version as .h5. If the .xlsx can't be saved, the names may only be in the .h5
        self.has_unsaved_changes = not self.save_df_to_disk(also_save_h5=True)

    def update_all_widgets(self):
        self.update_duplicates_list()
        self.update_not_ided_list()
        self.update_custom_ided_list()

    def _dataframe_to_save(self) -> pd.DataFrame:
        """Does not contain 'ID1' column values that are the same as the original name"""
        df = self.df.copy()
        id_col = self.manual_id_column_name
        df[id_col] = df[id_col].where(df[id_col] != df[self.original_id_column_name], '')
        return df

    def save_df_to_disk(self, also_save_h5=True):
        """
        Saves the dataframe as a .h5 or .xlsx file, overwriting any existing file

        In principle the .h5 version would be used as a backup, but the .xlsx version is actually read

        Returns
        -------
        If the .xlsx file was saved
        """
        if self.filename is None:
            logging.warning("No filename set; not saving")
            return False
        df = self._dataframe_to_save()
        if also_save_h5:
            overwrite_safely(Path(self.filename).with_suffix('.h5'),
                             lambda fname: df.to_hdf(fname, key='df_with_missing', mode='w'))

        fname = self.filename
        try:
            if not fname.endswith(".xlsx"):
                raise FileNotFoundError(f"Filename must end with .xlsx; found {fname}")
            overwrite_safely(fname, lambda temporary: df.to_excel(temporary, index=False))
        except (PermissionError, FileNotFoundError):
            logging.warning(f"Error when saving {fname}; "
                            f"Do you have the file open in another program?")
            return False

        self.has_unsaved_changes = False
        self._unsaved_copy_timer.stop()
        if self._time_of_own_copy is not None and self._time_of_own_copy == self._time_of_unsaved_copy():
            self._delete_unsaved_copy()  # Not if it is from another session, which may still have unsaved changes
        self._time_of_own_copy = None
        return True

    @property
    def unsaved_filename(self) -> Path:
        """Copy of the table, only while there are unsaved changes. Must not be a name that is loaded with the project"""
        fname = Path(self.filename)
        return fname.with_name(f'{fname.stem}_unsaved.csv')

    def _remember_unsaved_changes(self, *_):
        self.has_unsaved_changes = True
        # Do not start again: otherwise there is no copy while the user is typing quickly
        if self.filename is not None and not self._unsaved_copy_timer.isActive():
            self._unsaved_copy_timer.start()

    def write_unsaved_copy(self) -> bool:
        """Written to a temporary file first, so that a crash does not destroy the last copy. Returns if it worked"""
        temporary = self.unsaved_filename.with_suffix('.tmp')
        try:
            self._dataframe_to_save().astype(str).to_csv(temporary, index=False)
            os.replace(temporary, self.unsaved_filename)
            self._time_of_own_copy = self._time_of_unsaved_copy()
            return True
        except OSError as e:
            logging.warning(f"Could not write a copy of the unsaved neuron names ({self.unsaved_filename}): {e}")
            return False

    def warn_that_saving_failed(self):
        """If there is no main window that asks whether to close"""
        message = f"The neuron names could not be saved in\n{self.filename}\nIs it open in another program, e.g. Excel?\n\n"
        if self.write_unsaved_copy():
            message += f"They are in {self.unsaved_filename.name}. You can restore them the next time you open this table."
        else:
            message += "They could not be saved in another file either."
        QMessageBox.warning(self, "The neuron names were not saved", message)

    def _time_of_unsaved_copy(self) -> Optional[int]:
        return self.unsaved_filename.stat().st_mtime_ns if self.unsaved_filename.exists() else None

    def _delete_unsaved_copy(self):
        try:
            self.unsaved_filename.unlink(missing_ok=True)
        except OSError as e:
            logging.warning(f"Could not delete {self.unsaved_filename}: {e}")

    def find_unsaved_changes(self) -> Optional[List[Tuple[int, int, str]]]:
        """
        Compares the table with the copy that an earlier session left, i.e. that was not closed normally

        Returns
        -------
        Row, column and text of each cell that is different in the copy. None if there is no copy
        """
        if self.filename is None or not self.unsaved_filename.exists():
            return None
        try:
            copy = pd.read_csv(self.unsaved_filename, dtype=str, na_filter=False)
            copy = copy.drop_duplicates(self.original_id_column_name).set_index(self.original_id_column_name)
        except (OSError, ValueError, KeyError) as e:
            logging.warning(f"Could not read the unsaved neuron names ({self.unsaved_filename}): {e}")
            return None
        # The file could have changed since then, so do not rely on the order of the rows and columns
        df = self._dataframe_to_save().astype(str)
        return [(row, col, copy.at[neuron, column]) for row, neuron in enumerate(df[self.original_id_column_name])
                for col, column in enumerate(df.columns)
                if neuron in copy.index and column in copy.columns and copy.at[neuron, column] != df.iat[row, col]]

    def offer_to_restore_unsaved_changes(self):
        """If the GUI crashed in an earlier session, or could not save, ask the user if the changes should be used"""
        changes = self.find_unsaved_changes()
        if changes is not None:
            copied_at = self.unsaved_filename.stat().st_mtime
            is_saved_table_newer = self._saved_at is not None and self._saved_at > copied_at
            if is_saved_table_newer:
                # Somebody worked on the saved table since then: do not delete what they added
                changes = [(row, col, text) for row, col, text in changes if text != '']
            if len(changes) > 0:
                self._ask_to_restore(changes, datetime.fromtimestamp(copied_at), is_saved_table_newer)
            elif not self.has_unsaved_changes:
                # Everything was saved. Otherwise the old names would be offered after somebody edits the saved file
                self._delete_unsaved_copy()
        if self.has_unsaved_changes:
            self._remember_unsaved_changes()  # Only now: this overwrites the copy

    def _ask_to_restore(self, changes: List[Tuple[int, int, str]], copied_at: datetime, is_saved_table_newer: bool):
        df = self._dataframe_to_save()
        examples = [f"{df.at[row, self.original_id_column_name]}: {text or 'no name'} "
                    f"(saved: {df.iat[row, col] or 'no name'})"
                    for row, col, text in changes if col == self.manual_id_column_idx]
        if len(examples) > 8:
            examples = examples[:8] + [f'... and {len(examples) - 8} more']
        # With the time, to keep all of them
        declined = self.unsaved_filename.with_name(
            f'{Path(self.filename).stem}_not_restored_{copied_at:%Y-%m-%d_%H-%M-%S}.csv')
        message = [f"The table of neuron names has changes from {copied_at:%Y-%m-%d %H:%M} that were not saved, probably "
                   f"because the trace explorer crashed. Neurons with changes: {len({row for row, _, _ in changes})}."]
        if len(examples) > 0:
            message.append('\n'.join(examples))
        if is_saved_table_newer:
            saved_at = datetime.fromtimestamp(self._saved_at)
            message.append(f"Careful: the saved table was changed later ({saved_at:%Y-%m-%d %H:%M}). "
                           f"If a neuron has different names, restoring uses the older one.")
        message += ["Do you want to restore them?",
                    f"If somebody else has this project open right now, choose No: these are their changes.\n"
                    f"If you choose No, they are kept in {declined.name}."]
        choice = QMessageBox.question(self, self.windowTitle() or "Unsaved neuron names", '\n\n'.join(message),
                                      QMessageBox.Yes | QMessageBox.No,
                                      QMessageBox.No if is_saved_table_newer else QMessageBox.Yes)
        if choice == QMessageBox.Yes:
            self._time_of_own_copy = self._time_of_unsaved_copy()
            self._restore(changes)
        else:
            try:
                os.replace(self.unsaved_filename, declined)
            except OSError as e:
                logging.warning(f"Could not rename {self.unsaved_filename}: {e}")

    def _restore(self, changes: List[Tuple[int, int, str]]):
        original_names, old_names, new_names = [], [], []
        for row, col, text in changes:
            old = str(self.df.iat[row, col])
            try:
                self._set_dataframe_cell(row, col, text)
            except ValueError:
                logging.warning(f"Could not restore {self.df.columns[col]}: {text} is not a number")
                continue
            if col == self.manual_id_column_idx:
                original_names.append(str(self.df.at[row, self.original_id_column_name]))
                old_names.append(old)
                new_names.append(text)
        self.update_table_from_dataframe()
        self.update_all_widgets()
        # Also if no names changed (e.g. only notes): the changes are still not saved
        self.multiple_annotations_updated.emit(original_names, old_names, new_names)

    def update_duplicates_list(self):
        """Names that are used several times. AVAL and AVAL_ (uncertain) are the same name"""
        self.duplicatesList.clear()
        neurons = {}
        for neuron, name in zip(self.df[self.original_id_column_name], self.df[self.manual_id_column_name].astype(str)):
            neurons.setdefault(name_without_uncertain_mark(name), []).append((neuron, name))
        for name, same_name in neurons.items():
            if len(same_name) > 1 and name not in ('', 'nan'):
                shown = [neuron if original == name else f"{neuron} as {original}" for neuron, original in same_name]
                self.duplicatesList.addItem(f"{name} ({', '.join(shown)})")

    def update_not_ided_list(self):
        self.notIdedList.clear()

        # Remove any id's that have been finished
        df = self.df
        unique_ids = set(df[self.manual_id_column_name].unique())
        ids_to_do = self.get_set_of_neurons_to_id()
        if ids_to_do is None:
            return

        not_yet_done_ids = list(ids_to_do.difference(unique_ids))

        # Make sure all entries are strings
        not_yet_done_ids = [str(x) for x in not_yet_done_ids]

        # Update widget
        self.notIdedList.addItems(not_yet_done_ids)

    def update_custom_ided_list(self):
        # Clear the duplicate list
        self.customIdedList.clear()

        # Remove any id's that aren't on the hardcoded list
        df = self.df
        unique_ids = set(df[self.manual_id_column_name].unique())
        ids_to_do = self.get_set_of_neurons_to_id()
        if ids_to_do is None:
            return

        custom_ids = list(unique_ids.difference(ids_to_do))
        # Make sure all entries are strings
        custom_ids = [str(x) for x in custom_ids]

        # Update widget
        self.customIdedList.addItems(custom_ids)

    def original2custom(self, remove_empty=False):
        """
        Mapping between original names and custom ids, as currently annotated
        """
        df = self.df
        id_col = self.manual_id_column_name
        orig_col = self.original_id_column_name

        # Create dictionary from these two columns
        mapping = dict(zip(df[orig_col], df[id_col]))
        mapping = {str(k): str(v) for k, v in mapping.items() if not (remove_empty and v == '')}
        return mapping

    def swap_left_right_annotations(self):
        """
        Swap the ID'ed neurons that are left/right, also if they are uncertain; see swap_left_right
        """
        df = self.df
        id_col = self.manual_id_column_name
        # For updating the GUI
        all_original_names = []
        all_old_names = []
        all_new_names = []

        for i, row in df.iterrows():
            starting_id = str(row[id_col])
            new_id = swap_left_right(starting_id)
            if new_id != starting_id:
                df.at[i, id_col] = new_id
                logging.info(f"Swapping {starting_id} to {new_id}")
                all_original_names.append(str(row[self.original_id_column_name]))
                all_old_names.append(starting_id)
                all_new_names.append(new_id)

        # Update these GUI elements
        self.update_table_from_dataframe()
        self.update_all_widgets()

        # Update parent GUI elements, if any
        self.multiple_annotations_updated.emit(all_original_names, all_old_names, all_new_names)

    def delete_all_annotations(self):
        """
        Delete all annotations with a confirmation popup
        """
        choice = QMessageBox.warning(
            self,
            "Confirm Delete All Annotations",
            "Are you sure you want to delete all annotations? This action cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
        )

        if choice == QMessageBox.Yes:
            df = self.df
            id_col = self.manual_id_column_name
            # For updating the GUI
            all_original_names = []
            all_old_names = []
            all_new_names = []

            # Clear all manual annotations and track changes
            for i, row in df.iterrows():
                old_name = str(df.at[i, id_col])
                if old_name and old_name != '':  # Only track non-empty annotations
                    all_original_names.append(str(row[self.original_id_column_name]))
                    all_old_names.append(old_name)
                    all_new_names.append('')
                df.at[i, id_col] = ''
            
            # Update GUI elements
            self.update_table_from_dataframe()
            self.update_all_widgets()
            logging.info("All annotations deleted")

            # Update parent GUI elements, if any
            self.multiple_annotations_updated.emit(all_original_names, all_old_names, all_new_names)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    example = NeuronNameEditor(DEBUG=True)
    example.show()
    sys.exit(app.exec_())
