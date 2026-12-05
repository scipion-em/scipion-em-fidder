# -*- coding: utf-8 -*-
# **************************************************************************
# *
# * Authors:     Scipion Team
# *
# * National Center of Biotechnology, CSIC, Spain
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 2 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# **************************************************************************
from typing import Union

from fidder.protocols import ProtFidderDetectAndEraseFiducials
from pwem import ALIGN_2D
from pyworkflow.tests import setupTestProject, DataSet
from pyworkflow.utils import cyanStr, magentaStr, weakImport
from tomo.objects import SetOfTiltSeries
from tomo.protocols import ProtImportTs, ProtImportTsBase
from tomo.tests import RE4_STA_TUTO, DataSetRe4STATuto, TS_03, TS_54
from tomo.tests.test_base_centralized_layer import TestBaseCentralizedLayer
import glob
import json
import os
import shutil
from unittest import mock

import pyworkflow.protocol.constants as cons
from pyworkflow.protocol.protocol import FunctionStep
from tomo.tests.protocol_test_utils import SyntheticInputsTest, countReads, HiddenItems
from fidder.protocols import protocol_detect_and_erase_fiducials as fidderModule
from fidder.protocols.protocol_detect_and_erase_fiducials import OUTPUT_TS_FAILED_NAME

with weakImport("imod"):
    from imod.constants import OUTPUT_TILTSERIES_NAME
    from imod.protocols import ProtImodTsNormalization, ProtImodImportTransformationMatrix


class TestFidder(TestBaseCentralizedLayer):
    alignedTs = None
    unbinnedSRate = DataSetRe4STATuto.unbinnedPixSize.value
    binFactor = 4
    expectedTsSetSize = 2
    # Excluded views stuff
    excludedViewsDict = {
        TS_03: [0, 38, 39],
        TS_54: [0, 1, 38, 39, 40]
    }

    @classmethod
    def setUpClass(cls):
        setupTestProject(cls)
        cls.ds = DataSet.getDataSet(RE4_STA_TUTO)
        testTsIds = (TS_03, TS_54)
        cls.testAcqObjDict, cls.expectedDimsDict, cls.anglesCountDict = (
            DataSetRe4STATuto.genTestTsDicts(testTsIds,
                                             binFactor=cls.binFactor,
                                             isImod=True))  # The TS are binned using IMOD in these tests
        cls.expectedSetSize = len(testTsIds)
        cls.runPrevProtocols()

    @classmethod
    def runPrevProtocols(cls):
        print(cyanStr('--------------------------------- RUNNING PREVIOUS PROTOCOLS ---------------------------------'))
        cls._runPreviousProtocols()
        print(
            cyanStr('\n-------------------------------- PREVIOUS PROTOCOLS FINISHED ---------------------------------'))

    @classmethod
    def _runPreviousProtocols(cls):
        importedTs = cls._runImportTs()
        cls.alignedTs = cls._runImportTrMatrix(importedTs)

    @classmethod
    def _runImportTs(cls, filesPattern=DataSetRe4STATuto.tsPattern.value,
                     exclusionWords=DataSetRe4STATuto.exclusionWordsTs03ts54.value):
        print(magentaStr("\n==> Importing the tilt series:"))
        protImportTs = cls.newProtocol(ProtImportTs,
                                       filesPath=cls.ds.getFile(DataSetRe4STATuto.tsPath.value),
                                       filesPattern=filesPattern,
                                       exclusionWords=exclusionWords,
                                       anglesFrom=2,  # From tlt file
                                       voltage=DataSetRe4STATuto.voltage.value,
                                       magnification=DataSetRe4STATuto.magnification.value,
                                       sphericalAberration=DataSetRe4STATuto.sphericalAb.value,
                                       amplitudeContrast=DataSetRe4STATuto.amplitudeContrast.value,
                                       samplingRate=cls.unbinnedSRate,
                                       doseInitial=DataSetRe4STATuto.initialDose.value,
                                       dosePerFrame=DataSetRe4STATuto.dosePerTiltImgWithTltFile.value,
                                       tiltAxisAngle=DataSetRe4STATuto.tiltAxisAngle.value)

        cls.launchProtocol(protImportTs)
        tsImported = getattr(protImportTs, ProtImportTsBase.OUTPUT_NAME, None)
        return tsImported

    @classmethod
    def _runImportTrMatrix(cls, inTsSet):
        print(magentaStr("\n==> Importing the TS' transformation matrices with IMOD:"))
        protImportTrMatrix = cls.newProtocol(ProtImodImportTransformationMatrix,
                                             filesPath=cls.ds.getFile(DataSetRe4STATuto.tsPath.value),
                                             filesPattern=DataSetRe4STATuto.transformPattern.value,
                                             inputSetOfTiltSeries=inTsSet)
        cls.launchProtocol(protImportTrMatrix)
        outTsSet = getattr(protImportTrMatrix, OUTPUT_TILTSERIES_NAME, None)
        return outTsSet

    @classmethod
    def _runTsPreprocess(cls, inTsSet, binning=1):
        print(magentaStr(f"\n==> Running the TS preprocessing:"
                         f"\n\t- Binning factor = {binning}"))
        protTsNorm = cls.newProtocol(ProtImodTsNormalization,
                                     inputSetOfTiltSeries=inTsSet,
                                     binning=binning)
        cls.launchProtocol(protTsNorm)
        tsPreprocessed = getattr(protTsNorm, OUTPUT_TILTSERIES_NAME, None)
        return tsPreprocessed

    @classmethod
    def _excludeSetViews(cls, inSet: SetOfTiltSeries,
                         excludedViewsDict: Union[dict, None] = None) -> None:
        if not excludedViewsDict:
            excludedViewsDict = cls.excludedViewsDict
        objList = [obj.clone(ignoreAttrs=[]) for obj in inSet]
        for obj in objList:
            cls._excIntermediateSetViews(inSet, obj, excludedViewsDict[obj.getTsId()])

    @staticmethod
    def _excIntermediateSetViews(inSet, obj, excludedViewsList):
        tiList = [ti.clone() for ti in obj]
        for i, ti in enumerate(tiList):
            if i in excludedViewsList:
                ti._objEnabled = False
                obj.update(ti)
        obj.write()
        inSet.update(obj)
        inSet.write()

    def _checkTiltSeries(self, inTsSet, binningFactor=1, expectedDimensions=None,
                         testAcqObjDict=None, anglesCountDict=None, excludedViewsDict=None):
        if not testAcqObjDict:
            testAcqObjDict = self.testAcqObjDict
        if not anglesCountDict:
            anglesCountDict = self.anglesCountDict
        if not expectedDimensions:
            expectedDimensions = self.expectedDimsDict
        self.checkTiltSeries(inTsSet,
                             expectedSetSize=self.expectedSetSize,
                             expectedSRate=self.unbinnedSRate * binningFactor,
                             hasAlignment=True,  # TS alignment was imported
                             alignment=ALIGN_2D,
                             expectedDimensions=expectedDimensions,
                             testAcqObj=testAcqObjDict,
                             anglesCount=anglesCountDict,
                             isHeterogeneousSet=True,
                             excludedViewsDict=excludedViewsDict)

    def _runFidderTest(self, inTsSet, excludedViewsDict=None):
        if excludedViewsDict:
            evMsg = ' with excluded views.'
            evLabel = ', eV'
        else:
            evMsg = ''
            evLabel = ''

        print(magentaStr(f"\n==> Running fidder{evMsg}:"))
        protFidder = self.newProtocol(ProtFidderDetectAndEraseFiducials,
                                      inTsSet=inTsSet,
                                      gpuList='0 0',
                                      numberOfThreads=3)
        protFidder.setObjLabel(f'fidder{evLabel}')
        self.launchProtocol(protFidder)
        outTsSet = getattr(protFidder, protFidder._possibleOutputs.tiltSeries.name, None)
        self._checkTiltSeries(outTsSet,
                              binningFactor=self.binFactor,
                              excludedViewsDict=excludedViewsDict)

    def testFidder(self):
        binnedAlignedTs = self._runTsPreprocess(self.alignedTs,
                                                binning=self.binFactor)
        self._runFidderTest(binnedAlignedTs)

    def testFidderEv(self):
        binnedAlignedTs = self._runTsPreprocess(self.alignedTs,
                                                binning=self.binFactor)
        # Exclude some views at metadata level
        self._excludeSetViews(binnedAlignedTs)
        self._runFidderTest(binnedAlignedTs,
                            excludedViewsDict=self.excludedViewsDict)


class TestFidderStreaming(SyntheticInputsTest):
    """Streaming contracts of the fiducial eraser, without running fidder.

    The generator runs on a real project with real Sets, with the step scheduling and the poll sleep
    intercepted; what fidder writes (the erased images) is copied by the test from the unstacked ones.
    """
    OUTPUT = 'tiltSeries'
    STEP_NAMES = ('convertInputStep', 'predictAndEraseFiducialMaskStep', 'createOutputStep')

    def _newProtocol(self, tilts, closed=True):
        prot = self.proj.newProtocol(ProtFidderDetectAndEraseFiducials)
        prot.inTsSet.copy(self._tsSet('input', tilts, closed=closed))
        self.proj.saveProtocol(prot)
        prot.makePathsAndClean()
        prot.sRate = 1.0
        return prot

    def _runFidderGenerator(self, prot, onPoll=None):
        """The tsIds the generator scheduled, and whether it closed the outputs."""
        scheduled, closed = self._runGenerator(prot, fidderModule, 'createOutputStep', '_closeOutputSet',
                                               onPoll=onPoll)
        return [arg if isinstance(arg, str) else arg.getTsId() for arg, *_ in scheduled], closed

    def _allSteps(self, prot):
        steps = []

        def insert(func, *args, **kwargs):
            steps.append((func, args))
            return len(steps)

        with mock.patch.object(prot, '_insertFunctionStep', side_effect=insert), \
                mock.patch.object(fidderModule.time, 'sleep'):
            prot.stepsGeneratorStep()
        return [(func, args) for func, args in steps if func.__name__ in self.STEP_NAMES]

    def _process(self, prot, tsId, fidderWrites=True):
        """Run the steps of tsId as scheduled; fidder itself is replaced by copying the unstacked images.
        Returns the steps of tsId."""
        steps = [(func, args) for func, args in self._allSteps(prot)
                 if (args[0] if isinstance(args[0], str) else args[0].getTsId()) == tsId]
        for func, args in steps:
            if func.__name__ == 'predictAndEraseFiducialMaskStep':
                if fidderWrites:
                    for image in glob.glob(os.path.join(prot._getUnstackedImgsDir(tsId), '*.mrc')):
                        shutil.copy(image, prot._getUnstackedErasedImgsDir(tsId))
                continue
            func(*args)
        prot.itemTsIdReadList = []
        return steps

    def _published(self, prot, name=None):
        output = getattr(prot, name or self.OUTPUT, None)
        return sorted(item.getTsId() for item in output) if output else []

    def testAnEmptyTiltSeriesDoesNotKeepTheRunPolling(self):
        prot = self._newProtocol({'TS_01': 3, 'TS_02': 0})

        scheduled, closed = self._runFidderGenerator(prot)

        self.assertEqual(scheduled, ['TS_01'])
        self.assertTrue(closed, "The input is closed and nothing else can be processed: the outputs must be closed.")

    def testContinueProcessesAgainWhatFailedButNotWhatWasPublished(self):
        prot = self._newProtocol({'TS_01': 3, 'TS_02': 3, 'TS_03': 3})
        self._process(prot, 'TS_01')
        prot.failedItems = ['TS_02']
        self._process(prot, 'TS_02')
        self.assertEqual((self._published(prot), self._published(prot, OUTPUT_TS_FAILED_NAME)), (['TS_01'], ['TS_02']))

        # What Continue rebuilds: the same run with every in-memory state lost
        prot.itemTsIdReadList, prot.failedItems = [], []
        prot.__dict__.pop('_failedOutputsDropped', None)  # a new execution
        scheduled, closed = self._runFidderGenerator(prot)

        self.assertEqual(sorted(scheduled), ['TS_02', 'TS_03'],
                         "A published tilt series is not processed again; a failed one is.")
        self.assertIsNone(getattr(prot, OUTPUT_TS_FAILED_NAME, None),
                          "The failed output of the earlier run is dropped: it is made again with what fails now.")
        self.assertTrue(closed)

    def testARepeatedOutputStepPublishesOnce(self):
        prot = self._newProtocol({'TS_01': 3})
        steps = self._process(prot, 'TS_01')
        stackFn = prot._getTsNewFileName('TS_01')
        written = os.stat(stackFn).st_mtime_ns

        func, args = [(f, a) for f, a in steps if f.__name__ == 'createOutputStep'][0]
        func(*args)  # Run again (it was not marked as finished before a crash)

        self.assertEqual(self._published(prot), ['TS_01'])
        self.assertEqual(os.stat(stackFn).st_mtime_ns, written, "The stack of a published tilt series was rewritten.")

    def testATiltSeriesWhoseResultsAreMissingFailsAlone(self):
        prot = self._newProtocol({'TS_01': 3, 'TS_02': 3})
        # fidder left nothing for TS_01: its output step must not take the whole run down
        self._process(prot, 'TS_01', fidderWrites=False)
        self._process(prot, 'TS_02')

        self.assertEqual((self._published(prot), self._published(prot, OUTPUT_TS_FAILED_NAME)), (['TS_02'], ['TS_01']))

    def testTheStepsRunFromTheirPersistedArguments(self):
        prot = self._newProtocol({'TS_01': 3})

        firstArgs = {func.__name__: json.loads(FunctionStep(func, func.__name__, *args).argsStr.get())[0]
                     for func, args in self._allSteps(prot)}

        self.assertEqual(firstArgs, {name: 'TS_01' for name in self.STEP_NAMES})

    def testAFailedRunStopsTheGeneratorWithoutClosingTheOutputs(self):
        prot = self._newProtocol({'TS_01': 3})
        prot.setStatus(cons.STATUS_FAILED)

        scheduled, closed = self._runFidderGenerator(prot)

        self.assertEqual(scheduled, [], "The executor is already joining the generator: it must not schedule more work.")
        self.assertFalse(closed)

    def testPollingOnlyReadsTheTiltSeriesItHasNotSeen(self):
        prot = self._newProtocol({'TS_01': 3}, closed=False)
        patch, read = countReads(prot._getInTsSet())

        def produce(polls):
            if polls == 4:  # TS_02 arrives after a few idle polls and the producer closes
                self._appendTs('input', {'TS_02': 3})

        with patch:
            scheduled, closed = self._runFidderGenerator(prot, onPoll=produce)

        self.assertEqual(sorted(scheduled), ['TS_01', 'TS_02'])
        self.assertEqual(sorted(read), [1, 2], "Every poll re-read the whole input instead of only the tilt series not seen yet.")

    def testAClosedInputIsWaitedForUntilAllItsItemsAreVisible(self):
        prot = self._newProtocol({'TS_01': 3, 'TS_02': 3})
        with HiddenItems(prot._getInTsSet(), [2]) as hidden:
            scheduled, closed = self._runFidderGenerator(prot, onPoll=lambda polls: polls == 2 and hidden.show())

        self.assertEqual(sorted(scheduled), ['TS_01', 'TS_02'], "The output was closed before TS_02 was visible.")
        self.assertTrue(closed)

    def testAClosedInputThatNeverShowsAllItsItemsFails(self):
        prot = self._newProtocol({'TS_01': 3, 'TS_02': 3})

        with HiddenItems(prot._getInTsSet(), [2]):
            with self.assertRaisesRegex(RuntimeError, 'not coming', msg="TS_02 was silently left out."):
                self._runFidderGenerator(prot)
